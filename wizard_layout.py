"""wizard_layout.py - the window arranged for the experiment wizard.

While the wizard is open (owner's wish, 2026-12-11):

- LEFT: the plate navigator, large, with the left-hand sections folded up
  underneath it (still there, out of the way);
- CENTRE: the camera view;
- RIGHT: the wizard, wider, with the LIVE CHANNEL and CHANNEL SETTINGS
  sections moved into it, so that every step can be done from the wizard.

Everything is put back as it was when the wizard closes. Mixed into the
application class; the moves are of the existing widgets (their ids and
bindings stay), as ``set_map_big`` moves the plate map.
"""

from __future__ import annotations

from kivy.clock import Clock
from kivy.core.window import Window
from kivy.metrics import dp
from kivy.properties import BooleanProperty
from kivy.uix.boxlayout import BoxLayout

# Shares of the window width the side columns get at least.
LEFT_SHARE = 0.34
RIGHT_SHARE = 0.30
# Height share of the left column the plate map takes; the folded
# sections get the rest.
MAP_SHARE = 0.72
# Sections of the left column moved into the wizard.
TOOL_IDS = ('live_panel', 'channel_panel')


def _strong(w):
    """The widget itself (ids hold weak proxies, and a widget out of the
    tree would otherwise be collected)."""
    return getattr(w, '__self__', w)


class WizardLayoutMixin:
    wiz_layout_on = BooleanProperty(False)

    def wiz_layout(self, on: bool):
        """Arrange the window for the wizard (``on``) or put it back."""
        if not self.root or bool(on) == self.wiz_layout_on:
            return
        try:
            if on:
                self._wiz_layout_apply()
            else:
                self._wiz_layout_undo()
        except Exception as e:     # never leave the window half moved
            self._set_status(f'Wizard layout: {e}')

    # ------------------------------------------------------------ apply

    def _wiz_layout_apply(self):
        ids = self.root.ids
        left, right = ids.get('left_split'), ids.get('right_split')
        scroll = ids.get('left_scroll')
        sections = ids.get('left_sections')
        plate = ids.get('plate_map')
        holder = ids.get('wiz_tools_holder')
        if None in (left, right, scroll, sections, plate, holder):
            return
        scroll, plate = _strong(scroll), _strong(plate)
        # The plate map out of the image area (or its hidden home): the
        # camera has the image area while the wizard is open.
        if self.map_big:
            self.set_map_big(False)
        saved = {'left_w': left.width, 'right_w': right.width,
                 'opened': {}, 'tools': []}
        # Left column: plate map above, the sections folded below.
        box = BoxLayout(orientation='vertical', spacing=dp(4))
        left.remove_widget(scroll)
        if plate.parent is not None:
            plate.parent.remove_widget(plate)
        plate.size_hint_y = MAP_SHARE
        scroll.size_hint_y = 1.0 - MAP_SHARE
        box.add_widget(plate)
        box.add_widget(scroll)
        left.add_widget(box)
        saved['box'] = box
        # The sections the wizard brings in, then every other one folded.
        for name in TOOL_IDS:
            w = ids.get(name)
            if w is None:
                continue
            w = _strong(w)
            parent = w.parent
            if parent is None:
                continue
            index = parent.children.index(w)
            parent.remove_widget(w)
            holder.add_widget(w)
            saved['tools'].append((w, parent, index, w.open))
            w.open = True
        for w in list(sections.children):
            if hasattr(w, 'open') and getattr(w, 'show_header', False):
                saved['opened'][w] = w.open
                w.open = False
        # Room: the map wide enough to point in a well, the wizard wide
        # enough not to be cramped.
        left.width = max(left.width, Window.width * LEFT_SHARE)
        right.width = max(right.width, Window.width * RIGHT_SHARE)
        plate.wheel_focus = True
        plate.follow_stage = True
        self._wiz_saved = saved
        self.wiz_layout_on = True
        Clock.schedule_once(lambda dt: (plate.redraw(),
                                        self._update_plate_marker()), 0)

    # ------------------------------------------------------------- undo

    def _wiz_layout_undo(self):
        saved = getattr(self, '_wiz_saved', None)
        self.wiz_layout_on = False
        self._wiz_saved = None
        if not saved:
            return
        ids = self.root.ids
        left, right = ids.get('left_split'), ids.get('right_split')
        scroll = _strong(ids.get('left_scroll'))
        plate = _strong(ids.get('plate_map'))
        home = ids.get('plate_map_home')
        box = saved.get('box')
        # The sections back where they were, opened as they were.
        for w, parent, index, was_open in reversed(saved['tools']):
            if w.parent is not None:
                w.parent.remove_widget(w)
            parent.add_widget(w, index=min(index, len(parent.children)))
            w.open = was_open
        for w, was_open in saved['opened'].items():
            w.open = was_open
        if box is not None:
            for w in (plate, scroll):
                if w.parent is box:
                    box.remove_widget(w)
            if box.parent is left:
                left.remove_widget(box)
        scroll.size_hint_y = 1
        left.add_widget(scroll)
        plate.size_hint_y = 1
        if home is not None and plate.parent is None:
            home.add_widget(plate)
        left.width = saved['left_w']
        right.width = saved['right_w']
        plate.wheel_focus = False
