from __future__ import annotations
import math
import numpy as np
from kivy.graphics import (PushMatrix, PopMatrix, Rotate,
                           Color, Ellipse, Line, Rectangle, Mesh,
                           StencilPush, StencilUse, StencilUnUse, StencilPop)
from kivy.graphics.texture import Texture
from kivy.core.text import Label as CoreLabel
from kivy.properties import BooleanProperty, NumericProperty, StringProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image
from kivy.effects.scroll import ScrollEffect
from kivy.uix.scrollview import ScrollView
from kivy.uix.widget import Widget

import experiment


class DragAwareScrollView(ScrollView):
    """ScrollView that hands a press straight to a child marked
    ``captures_drag`` instead of treating the drag as a scroll (a quick
    drag on the plate map would otherwise scroll the panel). Scrolled past
    an end it stops there: Kivy's default effect let the panel swing past
    the end and spring back at every wheel notch."""

    def __init__(self, **kwargs):
        kwargs.setdefault('effect_cls', ScrollEffect)
        super().__init__(**kwargs)

    def on_touch_down(self, touch):
        button = getattr(touch, 'button', None) or ''
        # The mouse wheel goes to a child marked ``captures_scroll`` (the
        # plate map zooms with it) instead of scrolling the panel.
        want = 'captures_scroll' if button.startswith('scroll') \
            else 'captures_drag'
        if self.collide_point(*touch.pos):
            touch.push()
            touch.apply_transform_2d(self.to_local)
            try:
                for w in self.walk(restrict=True):
                    if (getattr(w, want, False)
                            and w.collide_point(*touch.pos)):
                        if w.on_touch_down(touch) or want == 'captures_drag':
                            return True
                        break       # wheel not used by the child: scroll
            finally:
                touch.pop()
        return super().on_touch_down(touch)


def serpentine(wells) -> list[tuple[int, int]]:
    """Order wells row by row, alternating direction, so the stage
    snakes through a group instead of flying back at each row end."""
    rows: dict[int, list[int]] = {}
    for r, c in set(wells):
        rows.setdefault(r, []).append(c)
    out = []
    for i, r in enumerate(sorted(rows)):
        cols = sorted(rows[r], reverse=bool(i % 2))
        out.extend((r, c) for c in cols)
    return out


def toggle_well_positions(positions: list, wells, turn_on: bool,
                          well_of, make) -> tuple[list, int]:
    """Turn wells on or off in a list of positions.

    ``well_of(position)`` gives the (row, col) a position lies in (or
    None); ``make((row, col))`` builds a position at a well center.
    Turning on appends one position per well that has none, in serpentine
    order; turning off drops every position inside the given wells.
    Positions outside any well are never touched. Returns the new list and
    how many positions were added or removed."""
    if turn_on:
        have = {well_of(p) for p in positions}
        new = [make(w) for w in serpentine(wells) if w not in have]
        return positions + new, len(new)
    gone = set(wells)
    kept = [p for p in positions if well_of(p) not in gone]
    return kept, len(positions) - len(kept)


class Collapsible(BoxLayout):
    """Accordion-style section: header button toggles the body open/shut.
    Child widgets declared inside it in kv are redirected into the body.
    The body is physically removed from the tree when collapsed (hidden
    widgets would otherwise still overlap and swallow touches)."""

    title = StringProperty('')
    open = BooleanProperty(False)
    show_header = BooleanProperty(True)
    # The section as a module of the workflow bar (workspaces.MODULES);
    # '' for a section inside another.
    module = StringProperty('')

    def __init__(self, **kwargs):
        self._body = None
        super().__init__(**kwargs)

    def _find_body(self):
        # ids hold weak references: keep a strong one, or the body is
        # garbage-collected while it is out of the tree (collapsed) and
        # the section can never be opened again.
        body = self.ids.get('body') if self.ids else None
        return getattr(body, '__self__', body)

    def add_widget(self, widget, *args, **kwargs):
        body = self._body or self._find_body()
        if body is not None and widget is not body:
            return body.add_widget(widget, *args, **kwargs)
        return super().add_widget(widget, *args, **kwargs)

    def on_kv_post(self, base_widget):
        self._body = self._find_body()
        if self._body is not None and not self.open and self._body.parent is self:
            super().remove_widget(self._body)
        return super().on_kv_post(base_widget)

    def on_open(self, instance, value):
        body = self._body
        if body is None:
            return
        if value and body.parent is None:
            super().add_widget(body)
        elif not value and body.parent is self:
            super().remove_widget(body)


class WellPlateFormat:
    """ANSI/SLAS microplate geometry (default: 96-well)."""

    PLATE_LENGTH_MM = 127.76
    PLATE_WIDTH_MM = 85.48

    def __init__(self, num_wells: int = 96):
        self.num_wells = num_wells
        if num_wells == 384:
            self.rows, self.cols = 16, 24
            self.well_spacing_mm = 4.5
            self.well_diameter = 3.3
            self.a1_offset_x = 12.13
            self.a1_offset_y = 8.99
        elif num_wells == 24:
            self.rows, self.cols = 4, 6
            self.well_spacing_mm = 19.3
            self.well_diameter = 15.6
            self.a1_offset_x = 14.38
            self.a1_offset_y = 13.49
        else:  # 96-well
            self.rows, self.cols = 8, 12
            self.well_spacing_mm = 9.0
            self.well_diameter = 6.4
            self.a1_offset_x = 14.38
            self.a1_offset_y = 11.24

    def get_well_name(self, row: int, col: int) -> str:
        return f"{chr(65 + row)}{col + 1}"

    def get_nominal_position(self, row: int, col: int) -> tuple[float, float]:
        """Well center relative to the A1 center, in mm (+x right, +y down)."""
        return col * self.well_spacing_mm, row * self.well_spacing_mm


class NavigatorPlateCalibration:
    def __init__(self, plate_format: WellPlateFormat):
        self.plate_format = plate_format


class FocusMap:
    def __init__(self):
        self.points = {}

    def add_point(self, well_name: str, x_mm: float, y_mm: float, z_mm: float):
        self.points[well_name] = {'x': x_mm, 'y': y_mm, 'z': z_mm}


class PlateFOVManager:
    def __init__(self, plate_format: WellPlateFormat, calib: NavigatorPlateCalibration, focus_map: FocusMap):
        self.plate_format = plate_format
        self.calib = calib
        self.focus_map = focus_map


class ZoomPanCameraWidget(Image):
    """Live camera viewport.

    - Bit-depth-aware display scaling: frames are scaled by the camera's
      significant bits (not min/max), so changing between 8/10/12/16-bit
      does NOT change on-screen brightness. An optional autoscale mode
      stretches to the frame's own min/max instead.
    - Per-channel LUT tint (grayscale / cyan / green / red / magenta).
    - Toggleable crosshair overlay for calibration.
    - Double-click reports the clicked point relative to the image center
      (in image pixels) via ``on_image_double_click(dx_px, dy_px)`` so the
      app can center the stage on it.
    """

    show_crosshair = BooleanProperty(False)
    # The region-of-interest tool the mouse draws with now (one of
    # roi.TOOLS), '' = none: the mouse is for centering as usual.
    roi_tool = StringProperty('')
    # The picture shown turned by 180 degrees, so that right and up on the
    # screen are right and up on the plate map (the app sets it from the
    # measured directions). Regions, the crosshair, double-clicks and the
    # wheel's position stay in the picture's own coordinates.
    turned = BooleanProperty(False)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fit_mode = 'contain'
        self.autoscale = False
        self.on_image_double_click = None  # callable(dx_px, dy_px)
        self.on_focus_scroll = None        # callable(direction: +1 up / -1 down)
        self.on_roi_drawn = None           # callable(region or None)
        # The region to outline (roi.py: fractions of the full frame) and
        # the part of the full frame the picture shows now (x0, y0, x1,
        # y1 as fractions; the whole of it unless it is cut to a region).
        self.roi_region = None
        self.roi_view = (0.0, 0.0, 1.0, 1.0)
        self._roi_pts = []                 # being drawn: widget coordinates
        self._roi_drag = False
        self._frame_px_w = 0
        self._frame_px_h = 0
        self.set_standby_texture()
        # The picture is DRAWN turned by 180 degrees when ``turned`` (the
        # texture stays as the camera gives it; the overlays, drawn after
        # the matrix is put back, are not turned).
        with self.canvas.before:
            PushMatrix()
            self._turn = Rotate(angle=0, origin=self.center)
        self.bind(pos=self._redraw_overlay, size=self._redraw_overlay,
                  show_crosshair=self._redraw_overlay,
                  roi_tool=self._roi_tool_changed)
        self.bind(pos=self._set_turn, size=self._set_turn,
                  turned=self._set_turn)
        self._redraw_overlay()

    def _set_turn(self, *args):
        self._turn.origin = self.center
        self._turn.angle = 180 if self.turned else 0
        self._redraw_overlay()

    def set_standby_texture(self):
        h, w = 480, 640
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = [15, 18, 24]
        tex = Texture.create(size=(w, h), colorfmt='rgb')
        tex.blit_buffer(img.tobytes(), colorfmt='rgb', bufferfmt='ubyte')
        tex.flip_vertical()
        self.texture = tex

    # ------------------------------------------------------------ display

    def _to_display_8bit(self, frame_np: np.ndarray,
                         significant_bits: int) -> np.ndarray:
        """Scale a mono frame to 8-bit for display without losing apparent
        brightness when the camera bit depth changes."""
        if self.autoscale:
            f_min = float(frame_np.min())
            f_max = float(frame_np.max())
            if f_max > f_min:
                norm = (frame_np.astype(np.float32) - f_min) * (255.0 / (f_max - f_min))
                return norm.astype(np.uint8)
            return np.clip(frame_np, 0, 255).astype(np.uint8)
        bits = max(int(significant_bits), 8)
        if frame_np.dtype == np.uint8 and bits <= 8:
            return frame_np
        if bits > 8:
            # A corrected frame can go past the camera's full scale (a
            # shading correction brightens the dim edge): shown white, not
            # wrapped round to black.
            if np.issubdtype(frame_np.dtype, np.integer):
                top = min((1 << bits) - 1, int(np.iinfo(frame_np.dtype).max))
                return (np.minimum(frame_np, frame_np.dtype.type(top))
                        >> (bits - 8)).astype(np.uint8)
            return np.clip(frame_np / float(1 << (bits - 8)), 0, 255).astype(np.uint8)
        return np.clip(frame_np, 0, 255).astype(np.uint8)

    def update_frame_texture(self, frame_np: np.ndarray, tint=None,
                             significant_bits: int = 8, clip_level=None,
                             clip_source=None):
        """``clip_level``: raw value at/above which a pixel is saturated;
        those pixels are painted red so clipping is visible regardless of
        display autoscale or LUT tint. ``clip_source``: the frame as the
        camera gave it, of the same size, when ``frame_np`` is corrected:
        saturation is judged on it."""
        if frame_np is None or not isinstance(frame_np, np.ndarray) or frame_np.size == 0:
            return

        try:
            frame_8u = self._to_display_8bit(frame_np, significant_bits)

            if len(frame_8u.shape) == 2:
                # Channel LUT tint (RGB weights 0..1). Weights of 0/1 are
                # the common case (grayscale, cyan, green, red, magenta)
                # and need no float math.
                if tint is None:
                    tint = (1.0, 1.0, 1.0)
                zeros = None
                chans = []
                for weight in tint[:3]:
                    if weight >= 0.999:
                        chans.append(frame_8u)
                    elif weight <= 0.001:
                        if zeros is None:
                            zeros = np.zeros_like(frame_8u)
                        chans.append(zeros)
                    else:
                        chans.append((frame_8u.astype(np.float32) * weight).astype(np.uint8))
                frame_rgb = np.stack(chans, axis=-1)
            else:
                frame_rgb = frame_8u

            if clip_level is not None:
                src = frame_np
                if isinstance(clip_source, np.ndarray) and \
                        clip_source.shape[:2] == frame_np.shape[:2]:
                    src = clip_source
                raw = src if src.ndim == 2 else src.max(axis=2)
                clipped = raw >= clip_level
                if clipped.any():
                    if frame_rgb is frame_np or not frame_rgb.flags.writeable:
                        frame_rgb = frame_rgb.copy()
                    frame_rgb[clipped] = (255, 0, 0)

            h, w = frame_rgb.shape[:2]
            self._frame_px_w, self._frame_px_h = w, h

            if self.texture is None or self.texture.width != w or self.texture.height != h:
                tex = Texture.create(size=(w, h), colorfmt='rgb')
                self.texture = tex

            buf = np.ascontiguousarray(frame_rgb[::-1, :]).tobytes()
            self.texture.blit_buffer(buf, colorfmt='rgb', bufferfmt='ubyte')
            self.canvas.ask_update()
            self._redraw_overlay()
        except Exception:
            pass

    # ------------------------------------------------- geometry / overlay

    def _display_rect(self) -> tuple[float, float, float, float]:
        """(x, y, w, h) of the letterboxed image area inside the widget."""
        nw, nh = self.norm_image_size
        x = self.center_x - nw / 2.0
        y = self.center_y - nh / 2.0
        return x, y, nw, nh

    def _redraw_overlay(self, *args):
        self.canvas.after.clear()
        with self.canvas.after:
            PopMatrix()         # ends the turn of the picture (canvas.before)
        x, y, w, h = self._display_rect()
        if self.show_crosshair:
            # The middle of the whole frame (the optical axis), also when
            # only a region of it is shown; circles of 5 and 15 % of it.
            cx, cy = self._frac_to_widget(0.5, 0.5)
            vx0, vy0, vx1, vy1 = self.roi_view
            full = min(w / max(vx1 - vx0, 1e-9), h / max(vy1 - vy0, 1e-9))
            with self.canvas.after:
                Color(0.1, 1.0, 0.3, 0.9)
                if y <= cy <= y + h:
                    Line(points=[x, cy, x + w, cy], width=1.0)
                if x <= cx <= x + w:
                    Line(points=[cx, y, cx, y + h], width=1.0)
                Line(circle=(cx, cy, full * 0.05), width=1.0)
                Line(circle=(cx, cy, full * 0.15), width=1.0)
        # The region of interest: its outline, and its rectangle (what is
        # kept) when the outline is not that rectangle itself.
        region = self.roi_region
        if region is not None and not self._roi_pts and w > 1 and h > 1:
            import roi
            pts = []
            for fx, fy in roi.outline(region):
                pts.extend(self._frac_to_widget(fx, fy))
            with self.canvas.after:
                if region['kind'] not in ('rectangle', 'square'):
                    b = roi.bounds(region)
                    x0, y0 = self._frac_to_widget(b[0], b[3])
                    x1, y1 = self._frac_to_widget(b[2], b[1])
                    Color(1.0, 0.85, 0.1, 0.45)
                    Line(rectangle=(x0, y0, x1 - x0, y1 - y0), width=1.0)
                Color(1.0, 0.85, 0.1, 0.95)
                Line(points=pts, width=1.2)
        if self._roi_pts:
            with self.canvas.after:
                Color(1.0, 0.85, 0.1, 0.95)
                if len(self._roi_pts) >= 2:
                    Line(points=self._roi_shape_points(), width=1.2)
                if self.roi_tool == 'polygon':
                    # The corners so far; the first one closes it.
                    for i, (px, py) in enumerate(self._roi_pts):
                        Line(circle=(px, py, 6 if i == 0 else 3), width=1.0)

    # ------------------------------------------------- region of interest

    def _frac_to_widget(self, fx: float, fy: float) -> tuple[float, float]:
        """Widget coordinates of a point given as fractions of the FULL
        frame (y down), with the part of it the picture shows now."""
        x, y, w, h = self._display_rect()
        vx0, vy0, vx1, vy1 = self.roi_view
        u = (fx - vx0) / max(vx1 - vx0, 1e-9)
        v = (fy - vy0) / max(vy1 - vy0, 1e-9)
        if self.turned:
            u, v = 1.0 - u, 1.0 - v
        return x + u * w, y + (1.0 - v) * h

    def _widget_to_frac(self, px: float, py: float) -> tuple[float, float]:
        x, y, w, h = self._display_rect()
        vx0, vy0, vx1, vy1 = self.roi_view
        u = min(max((px - x) / max(w, 1e-9), 0.0), 1.0)
        v = min(max(1.0 - (py - y) / max(h, 1e-9), 0.0), 1.0)
        if self.turned:
            u, v = 1.0 - u, 1.0 - v
        return vx0 + u * (vx1 - vx0), vy0 + v * (vy1 - vy0)

    def _in_image(self, px: float, py: float) -> bool:
        x, y, w, h = self._display_rect()
        return w > 1 and h > 1 and x <= px <= x + w and y <= py <= y + h

    def _roi_corner(self) -> tuple[float, float]:
        """The second corner of a box being dragged; for a square or a
        circle the shorter side decides (equal sides on the screen, which
        are equal sides in the image)."""
        (ax, ay), (bx, by) = self._roi_pts[0], self._roi_pts[-1]
        if self.roi_tool in ('square', 'circle'):
            side = min(abs(bx - ax), abs(by - ay))
            bx = ax + math.copysign(side, bx - ax)
            by = ay + math.copysign(side, by - ay)
        return bx, by

    def _roi_shape_points(self) -> list[float]:
        """What is being drawn, as a line in widget coordinates."""
        tool = self.roi_tool
        if tool in ('polygon', 'freehand'):
            return [c for p in self._roi_pts for c in p]
        (ax, ay), (bx, by) = self._roi_pts[0], self._roi_corner()
        if tool in ('ellipse', 'circle'):
            cx, cy, rx, ry = (ax + bx) / 2, (ay + by) / 2, (bx - ax) / 2, (by - ay) / 2
            out = []
            for i in range(73):
                a = 2 * math.pi * i / 72
                out.extend((cx + rx * math.cos(a), cy + ry * math.sin(a)))
            return out
        return [ax, ay, bx, ay, bx, by, ax, by, ax, ay]

    def _roi_tool_changed(self, *args):
        self._roi_pts = []
        self._roi_drag = False
        self._redraw_overlay()

    def _roi_finish(self):
        import roi
        tool = self.roi_tool
        if tool in ('polygon', 'freehand'):
            pts = list(self._roi_pts)
        else:
            pts = [self._roi_pts[0], self._roi_corner()]
        region = roi.make(tool, [self._widget_to_frac(*p) for p in pts])
        self._roi_pts = []
        self._roi_drag = False
        self._redraw_overlay()
        if self.on_roi_drawn:
            self.on_roi_drawn(region)

    def _roi_touch_down(self, touch) -> bool:
        tool = self.roi_tool
        if getattr(touch, 'button', 'left') == 'right':
            # Right button: give up what is being drawn (and the tool).
            self._roi_pts = []
            self._redraw_overlay()
            if self.on_roi_drawn:
                self.on_roi_drawn(None)
            return True
        if not self._in_image(*touch.pos):
            return True
        if tool == 'polygon':
            # A click is a corner; a double-click, or a click on the
            # first corner, closes it.
            first = self._roi_pts[0] if self._roi_pts else None
            near = first is not None and len(self._roi_pts) >= 3 and \
                math.hypot(touch.x - first[0], touch.y - first[1]) < 10
            if touch.is_double_tap or near:
                if len(self._roi_pts) >= 3:
                    self._roi_finish()
                return True
            self._roi_pts.append((touch.x, touch.y))
            self._redraw_overlay()
            return True
        self._roi_pts = [(touch.x, touch.y)]
        self._roi_drag = True
        touch.grab(self)
        return True

    def on_touch_move(self, touch):
        if touch.grab_current is self and self._roi_drag:
            x, y, w, h = self._display_rect()
            p = (min(max(touch.x, x), x + w), min(max(touch.y, y), y + h))
            if self.roi_tool == 'freehand':
                self._roi_pts.append(p)
            else:
                self._roi_pts = [self._roi_pts[0], p]
            self._redraw_overlay()
            return True
        return super().on_touch_move(touch)

    def on_touch_up(self, touch):
        if touch.grab_current is self and self._roi_drag:
            touch.ungrab(self)
            if len(self._roi_pts) >= 2:
                self._roi_finish()
            else:
                self._roi_pts = []
                self._roi_drag = False
            return True
        return super().on_touch_up(touch)

    # --------------------------------------------------------------- input

    def on_touch_down(self, touch):
        if self.collide_point(*touch.pos):
            # Mouse wheel over the image = fine focus (Z).
            if getattr(touch, 'button', '') in ('scrollup', 'scrolldown'):
                # Where in the picture the mouse is (fractions, y down):
                # for a view that zooms about it.
                x, y, w, h = self._display_rect()
                sf = (min(max((touch.x - x) / max(w, 1e-9), 0.0), 1.0),
                      min(max(1.0 - (touch.y - y) / max(h, 1e-9), 0.0), 1.0))
                self.scroll_frac = (1.0 - sf[0], 1.0 - sf[1]) \
                    if self.turned else sf
                if self.on_focus_scroll:
                    self.on_focus_scroll(1 if touch.button == 'scrolldown' else -1)
                return True
            if self.roi_tool:
                return self._roi_touch_down(touch)
            if touch.is_double_tap:
                x, y, w, h = self._display_rect()
                if w > 1 and h > 1 and self._frame_px_w > 0:
                    fx = (touch.x - (x + w / 2.0)) / w       # -0.5 .. +0.5
                    fy = (touch.y - (y + h / 2.0)) / h
                    if -0.5 <= fx <= 0.5 and -0.5 <= fy <= 0.5:
                        dx_px = fx * self._frame_px_w
                        # Screen +y is up; image rows grow downward.
                        dy_px = -fy * self._frame_px_h
                        if self.turned:     # in the picture's own pixels
                            dx_px, dy_px = -dx_px, -dy_px
                        if self.on_image_double_click:
                            self.on_image_double_click(dx_px, dy_px)
                        return True
        return super().on_touch_down(touch)


class WellPlateMapWidget(Widget):
    """Interactive well plate navigator map (LAS X Navigator style).

    Draws the current labware (round or square wells); shows the stage
    position as a marker and, during plate calibration, the guided target
    position. Double-click fires
    ``on_well_double_click(row, col, plate_x_mm, plate_y_mm)`` where the
    plate coordinates are the well center relative to the A1 center
    (+x toward the last column, +y toward the last row).

    Well on/off selection (only when ``on_wells_toggle`` is set): the
    widget shows ``active_wells`` filled and asks the owner to change them
    through ``on_wells_toggle(wells, turn_on)``; it never edits the set
    itself. A click toggles one well. A drag draws a rectangle and applies
    one action to every well whose center is inside it: the action a click
    on the starting well would have had (start on an on well = turn off,
    otherwise turn on); Shift forces on, Ctrl forces off.

    View: ``zoom`` 1 shows the whole plate; Ctrl + mouse wheel zooms about
    the cursor (the wheel alone focuses when the map is the main view),
    a right- or middle-button drag pans, and ``follow_stage``
    keeps the stage position in the middle. The live camera image is
    drawn on the plate at its true size and place (``set_live_image``).
    Once a well is drawn large (``precise``), a double-click goes to the
    exact point clicked instead of the well center.

    Wells' centre points (``set_centre_handles``, {well: plate mm}): each
    is drawn as a handle (ring with a cross). A press on a handle, or
    anywhere on that well's tiles (``set_tile_outlines``), followed by a
    drag moves the centre point, the well's tiles following under the
    mouse; it is kept inside that well's outline
    (``experiment.clamp_to_well``) and on release
    ``on_centre_moved(well, dx_mm, dy_mm)`` reports where it is, from the
    well's centre. A press there without a drag is the click it would
    have been; with Shift or Ctrl held it starts the rectangle as
    anywhere else. A double-click on a handle asks for the well's centre
    again (``on_centre_reset(well)``).
    """

    zoom = NumericProperty(1.0)
    follow_stage = BooleanProperty(False)
    # Draw the plate mirrored left to right (column 1 on the right): the
    # plate as it lies on this microscope. Only the picture is mirrored;
    # wells, positions and the live image all go through the same
    # mapping, so every click still lands on what is drawn there.
    flip_x = BooleanProperty(False)
    # The crosshair of the camera view, drawn on the field of view
    # outline: through its middle, along its own sides.
    show_crosshair = BooleanProperty(False)
    captures_scroll = True
    MAX_ZOOM = 400.0
    ZOOM_STEP = 1.25
    PRECISE_WELL_PX = 60.0     # well drawn at least this wide = precise

    DRAG_THRESHOLD_PX = 6.0
    HANDLE_GRAB_PX = 14.0      # a press this near a centre handle takes it
    HANDLE_RING_PX = 9.0
    # A single click acts after this delay, so that a double-click (move
    # the stage) is recognised first and never toggles the well. Without
    # it the work done on the first click delayed the second one past the
    # double-click window. 0 = act at once.
    CLICK_DELAY_S = 0.28

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.plate_format = WellPlateFormat(num_wells=96)
        self.labware = None            # LabwareDef overrides plate_format
        self.selected_well: tuple[int, int] | None = None
        self.marker_plate_mm: tuple[float, float] | None = None
        self.target_plate_mm: tuple[float, float] | None = None  # calibration
        self.position_markers: list[tuple[float, float]] = []    # protocol
        self.highlight_marker: int | None = None
        # Where focus will be set for the focus map: (x_mm, y_mm, moved).
        self.focus_markers: list[tuple[float, float, bool]] = []
        self.highlight_focus: int | None = None
        # The centre point a well's positions are generated around, where
        # it was set by hand (plate mm): a ring with a dot.
        self.centre_markers: list[tuple[float, float]] = []
        # The field of view of every position: (well or None, four
        # corners in plate mm), and the well of each position marker.
        self.tile_rects: list[tuple] = []
        self._tile_bbox: dict = {}
        self.position_marker_wells: list = []
        # Centre points that can be dragged: {(row, col): (x_mm, y_mm)}.
        self.centre_handles: dict = {}
        self.on_centre_moved = None       # callable(well, dx_mm, dy_mm)
        self.on_centre_reset = None       # callable(well)
        self._cdrag: dict | None = None
        self.on_well_double_click = None  # callable(row, col, x_mm, y_mm)
        self.on_well_selected = None      # callable(row, col, x_mm, y_mm)
        self.active_wells: set[tuple[int, int]] = set()
        self.on_wells_toggle = None       # callable(wells, turn_on)
        # A second, independent well marking (drawn struck through), e.g.
        # wells opted out of z-stacks. While mark_mode is on, clicks and
        # rectangles edit this marking through on_wells_flag instead.
        self.flagged_wells: set[tuple[int, int]] = set()
        self.on_wells_flag = None         # callable(wells, flag_on)
        self.mark_mode = False
        self._drag: dict | None = None
        self._last_toggle: tuple | None = None   # (well, turned_on, callback)
        self._pending: tuple | None = None       # (well, turn_on, cb, event)
        self.click_delay_s = self.CLICK_DELAY_S
        self.view_center_mm: tuple[float, float] | None = None
        self.live_texture = None
        self.live_corners_mm: list[tuple[float, float]] | None = None
        self.field_corners_mm: list[tuple[float, float]] | None = None
        self.snapshots: list[dict] = []
        self.on_point_double_click = None  # callable(x_mm, y_mm, well|None)
        # A double-click on the live image drawn on the map, at any zoom:
        # callable(fx, fy), the point as a fraction of the image from its
        # center (-0.5 .. 0.5, +x right, +y down in the image).
        self.on_live_double_click = None
        # Ctrl + wheel zooms. The wheel alone focuses (as on the camera
        # view) while wheel_focus is on, i.e. when the map is the main
        # view; otherwise it is left to the panel to scroll.
        self.on_focus_scroll = None        # callable(direction)
        self.wheel_focus = False
        # While point_click_mode is on, a single click reports the exact
        # point (on_point_click(x_mm, y_mm, well|None), mm from the A1
        # center) instead of switching a well; used to move or add
        # positions. A double-click still goes to the stage callbacks.
        self.on_point_click = None
        self.point_click_mode = False
        self._pending_point = None
        self._pan: dict | None = None
        self.bind(pos=self.redraw, size=self.redraw, zoom=self.redraw,
                  flip_x=self.redraw, show_crosshair=self.redraw)

    @property
    def captures_drag(self) -> bool:
        return self.on_wells_toggle is not None

    def set_active_wells(self, wells):
        self.active_wells = set(wells)
        self.redraw()

    # ----------------------------------------------------- labware access

    def _lw(self):
        return self.labware if self.labware is not None else self.plate_format

    def _spacing(self) -> tuple[float, float]:
        lw = self._lw()
        sx = getattr(lw, 'spacing_x_mm', None)
        sy = getattr(lw, 'spacing_y_mm', None)
        if sx is None:
            sx = sy = lw.well_spacing_mm
        return sx, sy

    def _well_size(self) -> tuple[float, float]:
        # The size measured by the plate calibration, when there is one.
        if getattr(self, 'well_size_override', None):
            return self.well_size_override
        lw = self._lw()
        wx = getattr(lw, 'well_size_x_mm', None)
        wy = getattr(lw, 'well_size_y_mm', None)
        if wx is None:
            wx = wy = lw.well_diameter
        return wx, wy

    def _plate_dims(self) -> tuple[float, float]:
        lw = self._lw()
        return (getattr(lw, 'plate_length_mm', WellPlateFormat.PLATE_LENGTH_MM),
                getattr(lw, 'plate_width_mm', WellPlateFormat.PLATE_WIDTH_MM))

    def set_labware(self, labware):
        self.labware = labware
        self.selected_well = None
        self.active_wells = set()
        self.flagged_wells = set()
        self._last_toggle = None
        self.view_center_mm = None
        self.live_corners_mm = None
        self.snapshots = []
        self.tile_rects, self._tile_bbox = [], {}
        self.centre_handles = {}
        self._cdrag = None
        if self.zoom != 1.0:
            self.zoom = 1.0        # redraws
        else:
            self.redraw()

    # ------------------------------------------------------------ mapping

    def _fit_size(self) -> tuple[float, float]:
        """Plate size on screen at zoom 1 (whole plate visible)."""
        pad = 8.0
        pl, pw = self._plate_dims()
        avail_w = max(self.width - 2 * pad, 10.0)
        avail_h = max(self.height - 2 * pad, 10.0)
        aspect = pl / pw
        if avail_w / avail_h > aspect:
            return avail_h * aspect, avail_h
        return avail_w, avail_w / aspect

    def _plate_draw_rect(self) -> tuple[float, float, float, float]:
        """(x, y, w, h) of the plate outline, keeping the physical aspect
        ratio. At zoom 1 it is centered in the widget; zoomed in, it is
        placed so that ``view_center_mm`` is in the middle (most of the
        plate is then outside the widget and clipped)."""
        w, h = self._fit_size()
        w, h = w * self.zoom, h * self.zoom
        if self.zoom <= 1.0 or self.view_center_mm is None:
            return (self.x + (self.width - w) / 2.0,
                    self.y + (self.height - h) / 2.0, w, h)
        pl, pw = self._plate_dims()
        cx, cy = self.view_center_mm
        return (self.center_x - self._vx(cx) / pl * w,
                self.center_y - h + cy / pw * h, w, h)

    def _vx(self, mm_x: float) -> float:
        """Plate x as drawn (from the left edge of the picture); its own
        inverse."""
        return self._plate_dims()[0] - mm_x if self.flip_x else mm_x

    # --------------------------------------------------------- zoom / pan

    @property
    def precise(self) -> bool:
        """True when a well is drawn large enough to point inside it."""
        pl, _ = self._plate_dims()
        return self._well_size()[0] / pl * self._plate_draw_rect()[2] \
            >= self.PRECISE_WELL_PX

    def _set_view_center(self, mm_x: float, mm_y: float):
        pl, pw = self._plate_dims()
        self.view_center_mm = (min(max(mm_x, 0.0), pl),
                               min(max(mm_y, 0.0), pw))

    def set_view(self, zoom: float, center_mm=None):
        """Set zoom and (optionally) the plate point shown in the middle."""
        zoom = min(max(float(zoom), 1.0), self.MAX_ZOOM)
        if center_mm is not None:
            self._set_view_center(*center_mm)
        if zoom <= 1.0:
            self.view_center_mm = None
        elif self.view_center_mm is None:
            pl, pw = self._plate_dims()
            self.view_center_mm = (pl / 2.0, pw / 2.0)
        if zoom != self.zoom:
            self.zoom = zoom       # redraws
        else:
            self.redraw()

    def zoom_by(self, factor: float, anchor=None):
        """Zoom in (>1) or out (<1). ``anchor`` is the screen point that
        stays put (the cursor); while following the stage, or with no
        anchor, the middle of the view stays put."""
        new = min(max(self.zoom * factor, 1.0), self.MAX_ZOOM)
        if self.follow_stage and self.marker_plate_mm is not None:
            self.set_view(new, self.marker_plate_mm)
            return
        if anchor is None:
            anchor = self.center
        mm = self._screen_to_mm(*anchor)
        fw, fh = self._fit_size()
        pl, pw = self._plate_dims()
        side = -1.0 if self.flip_x else 1.0
        cx = mm[0] - side * (anchor[0] - self.center_x) / (fw * new / pl)
        cy = mm[1] + (anchor[1] - self.center_y) / (fh * new / pw)
        self.set_view(new, (cx, cy))

    def zoom_fit(self):
        """Show the whole plate."""
        self.set_view(1.0)

    def zoom_to_span(self, center_mm, span_mm: float):
        """Center on a plate point with ``span_mm`` filling the smaller
        side of the widget."""
        fw, _ = self._fit_size()
        pl, _ = self._plate_dims()
        px_per_mm = fw / pl
        side = max(min(self.width, self.height), 10.0)
        self.set_view(side / (max(span_mm, 1e-3) * px_per_mm), center_mm)

    def zoom_to_stage(self, fields: float = 4.0):
        """Center on the stage position, with the camera field of view
        about 1/``fields`` of the view (one well if the field of view is
        not known)."""
        if self.marker_plate_mm is None:
            return
        if self.live_corners_mm:
            xs = [p[0] for p in self.live_corners_mm]
            ys = [p[1] for p in self.live_corners_mm]
            span = max(max(xs) - min(xs), max(ys) - min(ys)) * fields
        else:
            span = max(self._well_size()) * 1.6
        self.zoom_to_span(self.marker_plate_mm, span)

    def set_live_image(self, texture, corners_rel_mm):
        """Show the camera image on the plate. ``corners_rel_mm``: where
        the image's top-left, top-right, bottom-right and bottom-left
        corners are on the plate, relative to the A1 center (None hides
        the image). Does not redraw: follow with set_marker_plate_mm."""
        if texture is None or not corners_rel_mm:
            self.live_texture = self.live_corners_mm = None
            return
        lw = self._lw()
        self.live_texture = texture
        self.live_corners_mm = [(lw.a1_offset_x + x, lw.a1_offset_y + y)
                                for x, y in corners_rel_mm]

    def set_field_corners(self, corners_rel_mm):
        """The corners of the whole field of view (top-left, top-right,
        bottom-right, bottom-left, relative to the A1 center), for the
        crosshair; None when there is no image. Does not redraw."""
        if not corners_rel_mm:
            self.field_corners_mm = None
            return
        lw = self._lw()
        self.field_corners_mm = [(lw.a1_offset_x + x, lw.a1_offset_y + y)
                                 for x, y in corners_rel_mm]

    @staticmethod
    def crosshair_lines(corners):
        """The crosshair of a field drawn with these screen corners (TL, TR,
        BR, BL): (horizontal line, vertical line, centre, side) - the lines
        join the middles of opposite sides, so they follow the image's own
        axes and cross at its centre."""
        tl, tr, br, bl = corners

        def mid(a, b):
            return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        left, right, top, bottom = mid(tl, bl), mid(tr, br), mid(tl, tr), mid(bl, br)
        cx = (tl[0] + tr[0] + br[0] + bl[0]) / 4.0
        cy = (tl[1] + tr[1] + br[1] + bl[1]) / 4.0
        side = min(math.hypot(tr[0] - tl[0], tr[1] - tl[1]),
                   math.hypot(bl[0] - tl[0], bl[1] - tl[1]))
        return [*left, *right], [*top, *bottom], (cx, cy), side

    @staticmethod
    def selected_line_width(well_radius_px: float) -> float:
        """Half-thickness of the green line around a selected well: thick
        (3 px each side), thinner on wells drawn very small so the line
        does not fill them."""
        return float(min(3.0, max(1.5, 0.3 * well_radius_px)))

    def live_image_fraction(self, mm_x: float, mm_y: float):
        """Where a plate point is in the live image: (fx, fy) from the
        image center as a fraction of its width and height (+y down the
        image), or None when the point is outside it or no image is
        shown."""
        c = self.live_corners_mm
        if not c or len(c) != 4:
            return None
        (tlx, tly), (trx, try_), _br, (blx, bly) = c
        ux, uy = trx - tlx, try_ - tly          # along the top edge
        vx, vy = blx - tlx, bly - tly           # down the left edge
        det = ux * vy - uy * vx
        if abs(det) < 1e-12:
            return None
        px, py = mm_x - tlx, mm_y - tly
        a = (px * vy - py * vx) / det
        b = (ux * py - uy * px) / det
        if not (0.0 <= a <= 1.0 and 0.0 <= b <= 1.0):
            return None
        return a - 0.5, b - 0.5

    # Preview images left on the plate wherever an image was taken or the
    # live view rested. A new one replaces those it lands on.
    MAX_SNAPSHOTS = 600

    def add_snapshot(self, rgb: np.ndarray, corners_rel_mm) -> bool:
        """Leave a preview on the plate. ``rgb``: uint8 (h, w, 3), first
        row = top of the image. ``corners_rel_mm``: its top-left,
        top-right, bottom-right and bottom-left corners on the plate,
        relative to the A1 center. Must be called on the UI thread."""
        if rgb is None or not corners_rel_mm or rgb.ndim != 3:
            return False
        lw = self._lw()
        corners = [(lw.a1_offset_x + x, lw.a1_offset_y + y)
                   for x, y in corners_rel_mm]
        cx = sum(p[0] for p in corners) / 4.0
        cy = sum(p[1] for p in corners) / 4.0
        # Size of the image on the plate: an older preview whose center
        # is within a quarter of it is the same place and is replaced.
        span = min(math.hypot(corners[1][0] - corners[0][0],
                              corners[1][1] - corners[0][1]),
                   math.hypot(corners[3][0] - corners[0][0],
                              corners[3][1] - corners[0][1]))
        h, w = rgb.shape[:2]
        try:
            tex = Texture.create(size=(w, h), colorfmt='rgb')
            tex.blit_buffer(np.ascontiguousarray(rgb[::-1]).tobytes(),
                            colorfmt='rgb', bufferfmt='ubyte')
        except Exception:
            return False
        self.snapshots = [s for s in self.snapshots if math.hypot(
            s['center'][0] - cx, s['center'][1] - cy) > span * 0.25]
        self.snapshots.append({'center': (cx, cy), 'corners': corners,
                               'texture': tex})
        del self.snapshots[:-self.MAX_SNAPSHOTS]
        self.redraw()
        return True

    def clear_snapshots(self):
        self.snapshots = []
        self.redraw()

    def _mm_to_screen(self, mm_x: float, mm_y: float) -> tuple[float, float]:
        """Plate mm (origin = plate top-left corner, +y down) -> screen."""
        x, y, w, h = self._plate_draw_rect()
        pl, pw = self._plate_dims()
        sx = x + (self._vx(mm_x) / pl) * w
        sy = y + h - (mm_y / pw) * h
        return sx, sy

    def _screen_to_mm(self, sx: float, sy: float) -> tuple[float, float]:
        x, y, w, h = self._plate_draw_rect()
        pl, pw = self._plate_dims()
        mm_x = self._vx((sx - x) / w * pl)
        mm_y = (y + h - sy) / h * pw
        return mm_x, mm_y

    def _well_center_mm(self, row: int, col: int) -> tuple[float, float]:
        lw = self._lw()
        sx, sy = self._spacing()
        return (lw.a1_offset_x + col * sx, lw.a1_offset_y + row * sy)

    def _nearest_well(self, mm_x: float, mm_y: float) -> tuple[int, int] | None:
        lw = self._lw()
        sx, sy = self._spacing()
        col = round((mm_x - lw.a1_offset_x) / sx) if sx > 0 else 0
        row = round((mm_y - lw.a1_offset_y) / sy) if sy > 0 else 0
        if 0 <= row < lw.rows and 0 <= col < lw.cols:
            wx, wy = self._well_center_mm(row, col)
            lim = max(sx, sy) * 0.75
            if math.hypot(mm_x - wx, mm_y - wy) <= lim:
                return row, col
        return None

    def set_marker_plate_mm(self, x_mm_from_a1: float, y_mm_from_a1: float):
        """Place the stage-position marker (coords relative to A1 center)."""
        lw = self._lw()
        self.marker_plate_mm = (lw.a1_offset_x + x_mm_from_a1,
                                lw.a1_offset_y + y_mm_from_a1)
        if self.follow_stage and self.zoom > 1.0 and self._pan is None:
            self._set_view_center(*self.marker_plate_mm)
        self.redraw()

    def on_follow_stage(self, instance, value):
        if value and self.marker_plate_mm is not None and self.zoom > 1.0:
            self._set_view_center(*self.marker_plate_mm)
            self.redraw()

    def set_target_plate_mm(self, plate_mm: tuple[float, float] | None):
        """Show/clear the guided calibration target (plate top-left origin).
        A view zoomed in on the stage (the large map) is zoomed out as far
        as it takes to have the target in it too."""
        self.target_plate_mm = plate_mm
        if plate_mm is not None:
            self.keep_in_view(plate_mm)
        self.redraw()

    TARGET_RIM_PX = 26.0       # an out-of-view target is drawn this far in

    def keep_in_view(self, mm: tuple[float, float]):
        """Zoom out (never in) until the plate point ``mm`` is inside the
        view, keeping the middle of the view where it is."""
        if self.zoom <= 1.0 or self.view_center_mm is None \
                or self.width < 4 * self.TARGET_RIM_PX \
                or self.height < 4 * self.TARGET_RIM_PX:
            return
        sx, sy = self._mm_to_screen(*mm)
        dx, dy = abs(sx - self.center_x), abs(sy - self.center_y)
        half_w = self.width / 2.0 - self.TARGET_RIM_PX
        half_h = self.height / 2.0 - self.TARGET_RIM_PX
        need = max(dx / half_w, dy / half_h)
        if need > 1.0:
            self.set_view(self.zoom / need, self.view_center_mm)

    def target_on_screen(self) -> tuple[float, float, bool] | None:
        """Where the calibration target is drawn: at its own place, or,
        when that is outside the view, at the nearest point just inside
        the rim (third value True: it is then drawn with an arrow)."""
        if self.target_plate_mm is None:
            return None
        sx, sy = self._mm_to_screen(*self.target_plate_mm)
        m = min(self.TARGET_RIM_PX, self.width / 4.0, self.height / 4.0)
        cx = min(max(sx, self.x + m), self.right - m)
        cy = min(max(sy, self.y + m), self.top - m)
        return cx, cy, (abs(cx - sx) > 0.5 or abs(cy - sy) > 0.5)

    def set_position_markers(self, plate_mm_list: list[tuple[float, float]],
                             highlight: int | None = None, wells=None):
        """Show the protocol interaction positions (plate top-left origin);
        ``wells``: the well each belongs to, so that it follows its well's
        centre point while that is dragged."""
        self.position_markers = list(plate_mm_list)
        self.position_marker_wells = list(wells) if wells else []
        self.highlight_marker = highlight
        self.redraw()

    def set_tile_outlines(self, rects):
        """The field of view of every position: [(well or None, four
        corners in plate mm, top-left origin)]. Does not redraw: follow
        with set_position_markers."""
        self.tile_rects = [(w, [tuple(p) for p in c]) for w, c in rects]
        box: dict = {}
        for w, c in self.tile_rects:
            if w is None:
                continue
            xs = [p[0] for p in c]
            ys = [p[1] for p in c]
            b = box.get(w)
            box[w] = ((min(xs), min(ys), max(xs), max(ys)) if b is None else
                      (min(b[0], *xs), min(b[1], *ys),
                       max(b[2], *xs), max(b[3], *ys)))
        self._tile_bbox = box

    def set_centre_handles(self, handles):
        """Wells whose centre point can be dragged: {(row, col): (x_mm,
        y_mm)}, plate mm, top-left origin; empty = none (no dragging)."""
        handles = {tuple(w): (float(p[0]), float(p[1]))
                   for w, p in dict(handles).items()}
        if handles == self.centre_handles:
            return
        self.centre_handles = handles
        if self._cdrag is not None and self._cdrag['well'] not in handles:
            self._cdrag = None
        self.redraw()

    # ------------------------------------------- dragging a centre point

    def _centre_hit(self, sx: float, sy: float, handle_only: bool = False):
        """The well whose centre handle is at this screen point (the
        nearest within reach), else the selected well one of whose tiles
        is there; None when there is neither."""
        best, best_d = None, self.HANDLE_GRAB_PX
        for well, (cx, cy) in self.centre_handles.items():
            hx, hy = self._mm_to_screen(cx, cy)
            d = math.hypot(sx - hx, sy - hy)
            if d <= best_d:
                best, best_d = well, d
        if best is not None or handle_only:
            return best
        mx, my = self._screen_to_mm(sx, sy)
        for well in self.centre_handles:
            b = self._tile_bbox.get(well)
            if b and b[0] <= mx <= b[2] and b[1] <= my <= b[3]:
                return well
        return None

    def clamped_centre(self, well: tuple[int, int], mm_x: float,
                       mm_y: float) -> tuple[float, float]:
        """The plate point nearest to (mm_x, mm_y) that is inside the
        outline of ``well``."""
        wx, wy = self._well_center_mm(*well)
        dx, dy = experiment.clamp_to_well(
            mm_x - wx, mm_y - wy, *self._well_size(),
            getattr(self._lw(), 'shape', 'round'))
        return wx + dx, wy + dy

    def _drag_shift(self):
        """(well, dx_mm, dy_mm) of the centre point being dragged, or
        (None, 0, 0)."""
        d = self._cdrag
        if not d or not d['moved']:
            return None, 0.0, 0.0
        return (d['well'], d['cur'][0] - d['orig'][0],
                d['cur'][1] - d['orig'][1])

    def set_focus_markers(self, marks, highlight: int | None = None):
        """Show the focus map points ((x_mm, y_mm, moved), plate top-left
        origin); an empty list hides them."""
        marks = [(float(m[0]), float(m[1]), bool(m[2])) for m in marks]
        if marks == self.focus_markers and highlight == self.highlight_focus:
            return
        self.focus_markers = marks
        self.highlight_focus = highlight
        self.redraw()

    def set_centre_markers(self, marks):
        """Wells' own centre points (plate mm, top-left origin)."""
        marks = [tuple(m) for m in marks]
        if marks == self.centre_markers:
            return
        self.centre_markers = marks
        self.redraw()

    # ------------------------------------------------------------- drawing

    def _label_tex(self, text: str, size: float):
        cache = self.__dict__.setdefault('_label_cache', {})
        key = (text, int(round(size)))
        tex = cache.get(key)
        if tex is None:
            lab = CoreLabel(text=text, font_size=key[1], bold=True)
            lab.refresh()
            tex = lab.texture
            if len(cache) > 3000:
                cache.clear()
            cache[key] = tex
        return tex

    def _text_at(self, text: str, cx: float, cy: float, size: float,
                 colour=(0.85, 0.88, 0.93, 1.0), back: float = 0.35):
        """Text centred on screen (cx, cy) over a dark band."""
        tex = self._label_tex(text, size)
        x0, y0 = cx - tex.width / 2.0, cy - tex.height / 2.0
        if back > 0:
            Color(0.0, 0.0, 0.0, back)
            Rectangle(pos=(x0 - 1, y0), size=(tex.width + 2, tex.height))
        Color(*colour)
        Rectangle(texture=tex, pos=(x0, y0), size=tex.size)

    def _draw_well_names(self, lw, well_rx, well_ry, left, right, bottom, top):
        """Each well's name inside it at its top (when the wells are large
        enough on the screen), and the row letters beside column 1 and the
        column numbers above row A, in the plate's margin."""
        if lw.rows * lw.cols < 2:
            return
        x, y, w, h = self._plate_draw_rect()
        radius = min(well_rx, well_ry)
        if radius >= 11:
            size = min(max(radius * 0.42, 9.0), 20.0)
            for r in range(lw.rows):
                for c in range(lw.cols):
                    sx, sy = self._mm_to_screen(*self._well_center_mm(r, c))
                    if (sx + well_rx < left or sx - well_rx > right or
                            sy + well_ry < bottom or sy - well_ry > top):
                        continue
                    on = (r, c) in self.active_wells
                    colour = (0.75, 1.0, 0.8, 1.0) if on else (0.8, 0.84, 0.9, 0.9)
                    self._text_at(lw.get_well_name(r, c), sx,
                                  sy + well_ry - size * 0.85 - 2, size, colour)
        # Row letters and column numbers.
        if lw.cols > 1:
            a = self._mm_to_screen(*self._well_center_mm(0, 0))
            b = self._mm_to_screen(*self._well_center_mm(0, 1))
            pitch = abs(b[0] - a[0])
        else:
            pitch = 2 * well_rx
        size = min(max(pitch * 0.3, 9.0), 22.0)
        if pitch < 12:
            return
        head = (1.0, 0.9, 0.5, 1.0)
        for r in range(lw.rows):
            sx, sy = self._mm_to_screen(*self._well_center_mm(r, 0))
            edge = x + w if self.flip_x else x
            inner = sx + well_rx if self.flip_x else sx - well_rx
            hx = (edge + inner) / 2.0
            if abs(inner - edge) < size:                # no margin: outside the plate
                hx = edge + (size if self.flip_x else -size)
            if left <= hx <= right and bottom <= sy <= top:
                self._text_at(lw.get_well_name(r, 0)[:-1], hx, sy, size, head, 0.0)
        for c in range(lw.cols):
            sx, sy = self._mm_to_screen(*self._well_center_mm(0, c))
            edge = y + h
            inner = sy + well_ry
            hy = (edge + inner) / 2.0
            if abs(edge - inner) < size:
                hy = edge + size * 0.8
            if left <= sx <= right and bottom <= hy <= top:
                self._text_at(str(c + 1), sx, hy, size, head, 0.0)

    def redraw(self, *args):
        self.canvas.clear()
        lw = self._lw()
        x, y, w, h = self._plate_draw_rect()
        pl, pw = self._plate_dims()
        wx_mm, wy_mm = self._well_size()
        well_rx = (wx_mm / 2.0) / pl * w
        well_ry = (wy_mm / 2.0) / pw * h
        shape = getattr(lw, 'shape', 'round')
        left, right = self.x, self.right
        bottom, top = self.y, self.top
        with self.canvas:
            # Clip to the widget: a zoomed-in plate is larger than it.
            StencilPush()
            Rectangle(pos=self.pos, size=self.size)
            StencilUse()
            # Plate body
            Color(0.13, 0.15, 0.19, 1)
            Rectangle(pos=(x, y), size=(w, h))
            Color(0.45, 0.5, 0.58, 1)
            Line(rectangle=(x, y, w, h), width=1.2)
            # A1 corner chamfer marker (top-left; top-right when mirrored)
            if self.flip_x:
                Line(points=[x + w, y + h - 14, x + w - 14, y + h], width=1.2)
            else:
                Line(points=[x, y + h - 14, x + 14, y + h], width=1.2)
            # Previews left behind, oldest first (newer ones on top)
            for s in self.snapshots:
                pts = [self._mm_to_screen(*p) for p in s['corners']]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                if (max(xs) < left or min(xs) > right or
                        max(ys) < bottom or min(ys) > top):
                    continue
                tl, tr, br, bl = pts
                tc = s['texture'].tex_coords       # BL, BR, TR, TL
                Color(1, 1, 1, 1)
                Mesh(vertices=[bl[0], bl[1], tc[0], tc[1],
                               br[0], br[1], tc[2], tc[3],
                               tr[0], tr[1], tc[4], tc[5],
                               tl[0], tl[1], tc[6], tc[7]],
                     indices=[0, 1, 2, 3], mode='triangle_fan',
                     texture=s['texture'])
            # Live camera image, at its true size and place on the plate
            box = None
            if self.live_texture is not None and self.live_corners_mm:
                tl, tr, br, bl = [self._mm_to_screen(*p)
                                  for p in self.live_corners_mm]
                tc = self.live_texture.tex_coords   # BL, BR, TR, TL
                Color(1, 1, 1, 1)
                Mesh(vertices=[bl[0], bl[1], tc[0], tc[1],
                               br[0], br[1], tc[2], tc[3],
                               tr[0], tr[1], tc[4], tc[5],
                               tl[0], tl[1], tc[6], tc[7]],
                     indices=[0, 1, 2, 3], mode='triangle_fan',
                     texture=self.live_texture)
                box = [*tl, *tr, *br, *bl, *tl]
            # Wells
            for r in range(lw.rows):
                for c in range(lw.cols):
                    mmx, mmy = self._well_center_mm(r, c)
                    sx, sy = self._mm_to_screen(mmx, mmy)
                    if (sx + well_rx < left or sx - well_rx > right or
                            sy + well_ry < bottom or sy - well_ry > top):
                        continue        # outside the zoomed view
                    if (r, c) in self.flagged_wells:
                        Color(1.0, 0.3, 0.25, 1)
                        Line(points=[sx - well_rx, sy - well_ry,
                                     sx + well_rx, sy + well_ry], width=1.4)
                        Line(points=[sx - well_rx, sy + well_ry,
                                     sx + well_rx, sy - well_ry], width=1.4)
                    if self.selected_well == (r, c):
                        Color(0.1, 0.8, 1.0, 1)
                    else:
                        Color(0.35, 0.4, 0.48, 1)
                    if shape == 'square':
                        Line(rectangle=(sx - well_rx, sy - well_ry,
                                        2 * well_rx, 2 * well_ry), width=1.0)
                    else:
                        Line(ellipse=(sx - well_rx, sy - well_ry,
                                      2 * well_rx, 2 * well_ry), width=1.0)
                    if (r, c) in self.active_wells:
                        # Selected for the experiment: a thick green line
                        # along the well edge (no fill: the previews and
                        # the live image inside stay visible).
                        w = self.selected_line_width(min(well_rx, well_ry))
                        Color(0.15, 0.9, 0.4, 1)
                        if shape == 'square':
                            Line(rectangle=(sx - well_rx, sy - well_ry,
                                            2 * well_rx, 2 * well_ry),
                                 width=w, joint='miter')
                        else:
                            Line(ellipse=(sx - well_rx, sy - well_ry,
                                          2 * well_rx, 2 * well_ry), width=w)
            # Well names, and the row letters and column numbers along the
            # plate's edges (owner's rule, 2026-12-21: A1 top left, the same
            # names here and in the data viewer).
            self._draw_well_names(lw, well_rx, well_ry, left, right, bottom, top)
            # Protocol position markers
            # Many positions (tiles): small dots, so the pattern inside
            # each well stays readable instead of merging into a blob.
            dense = len(self.position_markers) > 150
            drag_well, drag_dx, drag_dy = self._drag_shift()
            flip = self.flip_x
            # (``w`` is no longer the plate's width after the wells.)
            bx, by, bw, bh = self._plate_draw_rect()

            def to_screen(mx, my):
                return (bx + ((pl - mx) if flip else mx) / pl * bw,
                        by + bh - my / pw * bh)
            # The field of view of every position (a well's tile array);
            # those of the well whose centre is being dragged follow it.
            Color(0.95, 0.75, 0.1, 0.75)
            for t_well, corners in self.tile_rects:
                ox, oy = ((drag_dx, drag_dy) if drag_well is not None
                          and t_well == drag_well else (0.0, 0.0))
                pts = [to_screen(cx + ox, cy + oy) for cx, cy in corners]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                if (max(xs) < left or min(xs) > right or
                        max(ys) < bottom or min(ys) > top):
                    continue
                if max(xs) - min(xs) < 4.0 and max(ys) - min(ys) < 4.0:
                    continue            # too small to tell from its mark
                Line(points=[c for p in pts for c in p] + list(pts[0]),
                     width=1.0)
            marker_wells = self.position_marker_wells
            for i, pm in enumerate(self.position_markers):
                if drag_well is not None and i < len(marker_wells) \
                        and marker_wells[i] == drag_well:
                    pm = (pm[0] + drag_dx, pm[1] + drag_dy)
                sx, sy = self._mm_to_screen(*pm)
                if i == self.highlight_marker:
                    Color(1.0, 0.85, 0.1, 1)
                    Line(points=[sx - 6, sy, sx, sy + 6, sx + 6, sy, sx, sy - 6,
                                 sx - 6, sy], width=1.6)
                elif dense:
                    Color(0.95, 0.75, 0.1, 0.9)
                    Rectangle(pos=(sx - 1, sy - 1), size=(2, 2))
                else:
                    Color(0.95, 0.75, 0.1, 0.9)
                    Line(points=[sx - 4, sy, sx, sy + 4, sx + 4, sy, sx, sy - 4,
                                 sx - 4, sy], width=1.1)
            # Focus map points: a square with a cross (white once moved
            # off the place it was generated at; larger for the one the
            # focus walk is at).
            for i, (fx, fy, moved) in enumerate(self.focus_markers):
                sx, sy = self._mm_to_screen(fx, fy)
                if sx < left - 12 or sx > right + 12 or \
                        sy < bottom - 12 or sy > top + 12:
                    continue
                r = 8 if i == self.highlight_focus else 5
                Color(0, 0, 0, 0.75)
                Line(rectangle=(sx - r, sy - r, 2 * r, 2 * r), width=2.6)
                if moved:
                    Color(1.0, 1.0, 1.0, 1)
                else:
                    Color(0.25, 0.85, 1.0, 1)
                Line(rectangle=(sx - r, sy - r, 2 * r, 2 * r), width=1.3)
                Line(points=[sx - r, sy, sx + r, sy], width=1.1)
                Line(points=[sx, sy - r, sx, sy + r], width=1.1)
            # Centre points set by hand: a magenta ring with a dot.
            for fx, fy in self.centre_markers:
                sx, sy = self._mm_to_screen(fx, fy)
                if sx < left - 12 or sx > right + 12 or \
                        sy < bottom - 12 or sy > top + 12:
                    continue
                Color(0, 0, 0, 0.75)
                Line(circle=(sx, sy, 7), width=2.6)
                Color(1.0, 0.35, 0.9, 1)
                Line(circle=(sx, sy, 7), width=1.3)
                Ellipse(pos=(sx - 2, sy - 2), size=(4, 4))
            # Centre points that can be dragged: a ring with a cross
            # (white while it is being dragged).
            ring = self.HANDLE_RING_PX
            for h_well, (fx, fy) in self.centre_handles.items():
                held = drag_well is not None and h_well == drag_well
                if held:
                    fx, fy = self._cdrag['cur']
                sx, sy = self._mm_to_screen(fx, fy)
                if sx < left - 16 or sx > right + 16 or \
                        sy < bottom - 16 or sy > top + 16:
                    continue
                arms = [[sx - ring - 4, sy, sx - 3, sy],
                        [sx + 3, sy, sx + ring + 4, sy],
                        [sx, sy - ring - 4, sx, sy - 3],
                        [sx, sy + 3, sx, sy + ring + 4]]
                for colour, extra in (((0, 0, 0, 0.8), 1.4),
                                      ((1.0, 1.0, 1.0, 1) if held else
                                       (1.0, 0.35, 0.9, 1), 0.0)):
                    Color(*colour)
                    Line(circle=(sx, sy, ring), width=1.5 + extra)
                    for pts in arms:
                        Line(points=pts, width=1.3 + extra)
            # Stage position marker: the field-of-view outline, plus the
            # cross and circle while the outline is too small to see.
            if box is not None:
                Color(0.15, 1.0, 0.35, 1)
                Line(points=box, width=1.1)
            if self.marker_plate_mm is not None:
                sx, sy = self._mm_to_screen(*self.marker_plate_mm)
                Color(0.15, 1.0, 0.35, 1)
                small = box is None or max(
                    abs(box[4] - box[0]), abs(box[5] - box[1])) < 40
                if small:
                    Line(points=[sx - 7, sy, sx + 7, sy], width=1.4)
                    Line(points=[sx, sy - 7, sx, sy + 7], width=1.4)
                    Line(circle=(sx, sy, 5), width=1.2)
                else:
                    Line(points=[sx - 5, sy, sx + 5, sy], width=1.0)
                    Line(points=[sx, sy - 5, sx, sy + 5], width=1.0)
            if self.show_crosshair:
                # As on the camera view: two lines through the middle of
                # the field and circles of 5 and 15 % of it.
                Color(0.1, 1.0, 0.3, 0.9)
                if self.field_corners_mm:
                    h_line, v_line, (cx, cy), side = self.crosshair_lines(
                        [self._mm_to_screen(*p) for p in self.field_corners_mm])
                    Line(points=h_line, width=1.0)
                    Line(points=v_line, width=1.0)
                    Line(circle=(cx, cy, side * 0.05), width=1.0)
                    Line(circle=(cx, cy, side * 0.15), width=1.0)
                elif self.marker_plate_mm is not None:
                    sx, sy = self._mm_to_screen(*self.marker_plate_mm)
                    Line(points=[sx - 20, sy, sx + 20, sy], width=1.0)
                    Line(points=[sx, sy - 20, sx, sy + 20], width=1.0)
            # Calibration target marker
            # (never out of sight: outside the view it is drawn at the rim
            # with an arrow toward where it is; a dark edge keeps it
            # readable over the live image)
            target = self.target_on_screen()
            if target is not None:
                sx, sy, outside = target
                marks = [[sx - 12, sy, sx - 4, sy], [sx + 4, sy, sx + 12, sy],
                         [sx, sy - 12, sx, sy - 4], [sx, sy + 4, sx, sy + 12]]
                if outside:
                    tx, ty = self._mm_to_screen(*self.target_plate_mm)
                    d = max(((tx - sx) ** 2 + (ty - sy) ** 2) ** 0.5, 1e-6)
                    ux, uy = (tx - sx) / d, (ty - sy) / d
                    tip = (sx + 20 * ux, sy + 20 * uy)
                    marks.append([sx + 9 * ux, sy + 9 * uy, *tip])
                    for side in (1.0, -1.0):
                        marks.append([*tip,
                                      tip[0] - 7 * ux + side * 5 * uy,
                                      tip[1] - 7 * uy - side * 5 * ux])
                for colour, extra in (((0, 0, 0, 0.8), 1.6),
                                      ((1.0, 0.35, 0.25, 1), 0.0)):
                    Color(*colour)
                    Line(circle=(sx, sy, 8), width=1.6 + extra)
                    for pts in marks:
                        Line(points=pts, width=1.6 + extra)
            StencilUnUse()
            Rectangle(pos=self.pos, size=self.size)
            StencilPop()

    # --------------------------------------------------------------- input

    def _modifiers(self) -> set[str]:
        try:
            from kivy.core.window import Window
            return set(Window.modifiers)
        except Exception:
            return set()

    def _rel_mm(self, well: tuple[int, int]) -> tuple[float, float]:
        """Well center relative to the A1 center."""
        sx, sy = self._spacing()
        return well[1] * sx, well[0] * sy

    def wells_in_screen_rect(self, x0: float, y0: float, x1: float,
                             y1: float) -> list[tuple[int, int]]:
        """Wells whose center lies inside the screen rectangle."""
        ax, ay = self._screen_to_mm(x0, y0)
        bx, by = self._screen_to_mm(x1, y1)
        lo_x, hi_x = min(ax, bx), max(ax, bx)
        lo_y, hi_y = min(ay, by), max(ay, by)
        lw = self._lw()
        out = []
        for r in range(lw.rows):
            for c in range(lw.cols):
                mx, my = self._well_center_mm(r, c)
                if lo_x <= mx <= hi_x and lo_y <= my <= hi_y:
                    out.append((r, c))
        return out

    def _draw_lasso(self):
        self.canvas.after.clear()
        d = self._drag
        if not d or not d['moved']:
            return
        (x0, y0), (x1, y1) = d['start'], d['cur']
        rgb = (1.0, 0.3, 0.25) if d['remove'] else (0.1, 0.8, 1.0)
        with self.canvas.after:
            Color(*rgb, 0.18)
            Rectangle(pos=(min(x0, x1), min(y0, y1)),
                      size=(abs(x1 - x0), abs(y1 - y0)))
            Color(*rgb, 1)
            Line(rectangle=(min(x0, x1), min(y0, y1),
                            abs(x1 - x0), abs(y1 - y0)), width=1.2)

    def _select(self, well: tuple[int, int]):
        self.selected_well = well
        self.redraw()
        if self.on_well_selected:
            self.on_well_selected(well[0], well[1], *self._rel_mm(well))

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return super().on_touch_down(touch)
        button = getattr(touch, 'button', None) or ''
        if button.startswith('scroll'):
            if 'ctrl' in self._modifiers():
                # Kivy reports wheel-forward as 'scrolldown': zoom in.
                self.zoom_by(self.ZOOM_STEP if button == 'scrolldown'
                             else 1.0 / self.ZOOM_STEP, anchor=touch.pos)
                return True
            if self.wheel_focus and self.on_focus_scroll is not None:
                # Same direction as on the camera view.
                self.on_focus_scroll(1 if button == 'scrolldown' else -1)
                return True
            # The small map zooms. The wheel is never passed on to the
            # panel the map sits in: scrolling that panel slid the map
            # (and the camera view beside it) out of sight under the
            # mouse.
            self.zoom_by(self.ZOOM_STEP if button == 'scrolldown'
                         else 1.0 / self.ZOOM_STEP, anchor=touch.pos)
            return True
        if button in ('right', 'middle'):
            if self.zoom > 1.0 and self.view_center_mm is not None:
                self._pan = {'start': touch.pos,
                             'center': self.view_center_mm}
                touch.grab(self)
            return True
        mm = self._screen_to_mm(touch.x, touch.y)
        well = self._nearest_well(*mm)

        if touch.is_double_tap and self._pending_point is not None:
            # The first click of this double-click was not a point edit.
            self._pending_point.cancel()
            self._pending_point = None
        if self.centre_handles:
            hit = self._centre_hit(touch.x, touch.y,
                                   handle_only=touch.is_double_tap)
            if hit is not None and touch.is_double_tap:
                # On a handle: that well's centre point goes back to the
                # well's centre. The first click's own action is dropped
                # (or undone if it has been applied).
                if self._pending is not None:
                    self._pending[3].cancel()
                    self._pending = None
                elif self._last_toggle and self._last_toggle[0] == hit:
                    self._last_toggle[2]([hit], not self._last_toggle[1])
                self._last_toggle = None
                if self.on_centre_reset is not None:
                    self.on_centre_reset(hit)
                return True
            if hit is not None and not ({'shift', 'ctrl'} & self._modifiers()):
                # On a handle or the well's tiles: a drag moves the centre
                # point; without a drag it is the click it would have been.
                cx, cy = self.centre_handles[hit]
                self._cdrag = {'well': hit, 'start': touch.pos,
                               'grab': (mm[0] - cx, mm[1] - cy),
                               'orig': (cx, cy), 'cur': (cx, cy),
                               'moved': False, 'mm': mm, 'near': well}
                touch.grab(self)
                return True

        if self.point_click_mode and self.on_point_click is not None \
                and not touch.is_double_tap:
            self._point_click(mm, well)
            return True

        if touch.is_double_tap and self.on_live_double_click is not None:
            # On the live image: bring that pixel to the center, whatever
            # the zoom (never the well center), by the image itself.
            frac = self.live_image_fraction(*mm)
            if frac is not None:
                if self._pending is not None:
                    self._pending[3].cancel()
                    self._pending = None
                elif self._last_toggle and self._last_toggle[0] == well:
                    self._last_toggle[2]([well], not self._last_toggle[1])
                self._last_toggle = None
                self.on_live_double_click(*frac)
                return True

        if touch.is_double_tap:
            if self.precise and self.on_point_double_click is not None:
                # Zoomed in: go to the exact point, not the well center.
                pl, pw = self._plate_dims()
                if 0.0 <= mm[0] <= pl and 0.0 <= mm[1] <= pw:
                    if self._pending is not None:
                        self._pending[3].cancel()
                        self._pending = None
                    elif self._last_toggle and self._last_toggle[0] == well:
                        self._last_toggle[2]([well], not self._last_toggle[1])
                    self._last_toggle = None
                    lw = self._lw()
                    self.on_point_double_click(mm[0] - lw.a1_offset_x,
                                               mm[1] - lw.a1_offset_y, well)
                return True
            if well is None:
                return True
            # A double-click only moves the stage: drop the first click's
            # pending toggle, or undo it if it has already been applied.
            if self._pending is not None:
                self._pending[3].cancel()
                self._pending = None
            elif self._last_toggle and self._last_toggle[0] == well:
                self._last_toggle[2]([well], not self._last_toggle[1])
            self._last_toggle = None
            self.selected_well = well
            self.redraw()
            if self.on_well_double_click:
                self.on_well_double_click(well[0], well[1],
                                          *self._rel_mm(well))
            return True

        if self.on_wells_toggle is None:
            if well is not None:
                self._select(well)
            return True

        self._fire_pending()        # an earlier click on another well
        marking = self.mark_mode and self.on_wells_flag is not None
        current = self.flagged_wells if marking else self.active_wells
        mods = self._modifiers()
        if 'shift' in mods:
            remove = False
        elif 'ctrl' in mods:
            remove = True
        else:
            remove = well is not None and well in current
        self._drag = {'start': touch.pos, 'cur': touch.pos, 'well': well,
                      'remove': remove, 'moved': False,
                      'cb': self.on_wells_flag if marking
                      else self.on_wells_toggle}
        touch.grab(self)
        return True

    def _point_click(self, mm, well):
        """A single click in point_click_mode: report the exact point
        (after the double-click window)."""
        pl, pw = self._plate_dims()
        if not (0.0 <= mm[0] <= pl and 0.0 <= mm[1] <= pw):
            return
        lw = self._lw()
        args = (mm[0] - lw.a1_offset_x, mm[1] - lw.a1_offset_y, well)
        if self._pending_point is not None:
            self._pending_point.cancel()
            self._pending_point = None
        if self.click_delay_s > 0:
            from kivy.clock import Clock

            def _fire(dt, args=args):
                self._pending_point = None
                self.on_point_click(*args)
            self._pending_point = Clock.schedule_once(
                _fire, self.click_delay_s)
        else:
            self.on_point_click(*args)

    def _click_well(self, well, turn_on: bool, cb):
        """A single click on a well: select it and switch it (after the
        double-click window)."""
        self._select(well)
        if self.click_delay_s > 0:
            from kivy.clock import Clock
            self._pending = (well, turn_on, cb, Clock.schedule_once(
                lambda dt: self._fire_pending(), self.click_delay_s))
        else:
            self._last_toggle = (well, turn_on, cb)
            cb([well], turn_on)

    def _centre_click(self, d: dict):
        """A press on a centre handle or a well's tiles that was not
        dragged: the click it would have been anywhere else."""
        mm, well = d['mm'], d['near']
        if self.point_click_mode and self.on_point_click is not None:
            self._point_click(mm, well)
        elif self.on_wells_toggle is None:
            if well is not None:
                self._select(well)
        elif well is not None:
            self._fire_pending()
            marking = self.mark_mode and self.on_wells_flag is not None
            current = self.flagged_wells if marking else self.active_wells
            self._click_well(well, well not in current,
                             self.on_wells_flag if marking
                             else self.on_wells_toggle)

    def on_touch_move(self, touch):
        if touch.grab_current is self and self._cdrag is not None:
            d = self._cdrag
            if not d['moved'] and math.hypot(
                    touch.x - d['start'][0],
                    touch.y - d['start'][1]) > self.DRAG_THRESHOLD_PX:
                d['moved'] = True
            if d['moved']:
                # The point under the mouse stays under it; the centre
                # never leaves its own well.
                mx, my = self._screen_to_mm(touch.x, touch.y)
                d['cur'] = self.clamped_centre(
                    d['well'], mx - d['grab'][0], my - d['grab'][1])
                self.redraw()
            return True
        if touch.grab_current is self and self._pan is not None:
            fw, fh = self._fit_size()
            pl, pw = self._plate_dims()
            p = self._pan
            self.follow_stage = False
            self._set_view_center(
                p['center'][0] - (-1.0 if self.flip_x else 1.0)
                * (touch.x - p['start'][0]) / (fw * self.zoom / pl),
                p['center'][1] + (touch.y - p['start'][1])
                / (fh * self.zoom / pw))
            self.redraw()
            return True
        if touch.grab_current is not self or self._drag is None:
            return super().on_touch_move(touch)
        d = self._drag
        d['cur'] = touch.pos
        if not d['moved'] and math.hypot(
                touch.x - d['start'][0],
                touch.y - d['start'][1]) > self.DRAG_THRESHOLD_PX:
            d['moved'] = True
        self._draw_lasso()
        return True

    def on_touch_up(self, touch):
        if touch.grab_current is not self:
            return super().on_touch_up(touch)
        touch.ungrab(self)
        if self._pan is not None:
            self._pan = None
            return True
        if self._cdrag is not None:
            c, self._cdrag = self._cdrag, None
            if not c['moved']:
                self._centre_click(c)
                return True
            # Shown where it was dropped until the owner has generated
            # the positions there.
            well = c['well']
            dx, dy = c['cur'][0] - c['orig'][0], c['cur'][1] - c['orig'][1]
            self.centre_handles[well] = c['cur']
            self.tile_rects = [
                (w, [(p[0] + dx, p[1] + dy) for p in pts] if w == well
                 else pts) for w, pts in self.tile_rects]
            b = self._tile_bbox.get(well)
            if b:
                self._tile_bbox[well] = (b[0] + dx, b[1] + dy,
                                         b[2] + dx, b[3] + dy)
            wells = self.position_marker_wells
            self.position_markers = [
                (m[0] + dx, m[1] + dy)
                if i < len(wells) and wells[i] == well else m
                for i, m in enumerate(self.position_markers)]
            self.redraw()
            if self.on_centre_moved is not None:
                wx, wy = self._well_center_mm(*well)
                self.on_centre_moved(well, c['cur'][0] - wx, c['cur'][1] - wy)
            return True
        d, self._drag = self._drag, None
        self.canvas.after.clear()
        if d is None:
            return True
        if d['moved']:
            wells = self.wells_in_screen_rect(*d['start'], *d['cur'])
            self._last_toggle = None
            if wells:
                d['cb'](wells, not d['remove'])
        elif d['well'] is not None:
            self._click_well(d['well'], not d['remove'], d['cb'])
        return True

    def _fire_pending(self):
        """Apply the single click that was waiting out the double-click
        window."""
        p, self._pending = self._pending, None
        if p is not None:
            p[3].cancel()
            self._last_toggle = (p[0], p[1], p[2])
            p[2]([p[0]], p[1])


class InteractiveScaledPlateCanvas(Widget):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.plate_format = WellPlateFormat(num_wells=96)


def attach_navigator_to_lumaviewpro(app_instance):
    plate_fmt = WellPlateFormat(num_wells=96)
    calib = NavigatorPlateCalibration(plate_fmt)
    focus_m = FocusMap()
    fov_m = PlateFOVManager(plate_fmt, calib, focus_m)

    app_instance.plate_format = plate_fmt
    app_instance.plate_calibration = calib
    app_instance.focus_map = focus_m
    app_instance.fov_manager = fov_m
