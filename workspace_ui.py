"""workspace_ui.py - the workflow bar across the top of the window and the
modules each workspace shows (``workspaces.py`` holds the pure rules).

LIVE | HIGH THROUGHPUT | DYNAMIC | DATA, and "Modules..." (owner's wish,
2026-12-22). A workspace sets what fills the image area (the camera, or the
plate map for HIGH THROUGHPUT) and which sections of the two side columns
are there: a section that is not shown is taken out of the window (not
just hidden, so it cannot swallow touches) and put back in its own place.
DATA opens the data viewer over the window. Mixed into the application
class.
"""

from __future__ import annotations

from kivy.clock import Clock
from kivy.factory import Factory
from kivy.metrics import dp
from kivy.properties import StringProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.scrollview import ScrollView

import workspaces as wsp

ON = (0.0, 0.62, 0.84, 1)
OFF = (0.196, 0.200, 0.216, 1)


class WorkspaceMixin:
    workspace = StringProperty(wsp.DEFAULT_WORKSPACE)

    # ------------------------------------------------------ the modules

    def ws_register(self):
        """Find every section that is a module (``Collapsible.module``) and
        remember where it stands, before any is taken out."""
        import plate_navigator as pn
        self._ws_mods = {}
        if not self.root:
            return
        for w in self.root.walk():
            if isinstance(w, pn.Collapsible) and w.module in wsp.MODULE_KEYS \
                    and w.module not in self._ws_mods and w.parent is not None:
                home = w.parent
                order = getattr(home, '_ws_order', None)
                if order is None:
                    order = list(reversed(home.children))   # top to bottom
                    home._ws_order = order
                self._ws_mods[w.module] = (w, home)

    def _ws_show(self, key: str, on: bool):
        got = getattr(self, '_ws_mods', {}).get(key)
        if got is None:
            return
        w, home = got
        if on and w.parent is None:
            home.add_widget(w, index=wsp.insert_index(
                home._ws_order, list(home.children), w))
        elif not on and w.parent is home:
            home.remove_widget(w)

    def ws_hidden_widgets(self) -> list:
        """The sections taken out of the window (for saving a layout)."""
        return [w for w, _h in getattr(self, '_ws_mods', {}).values()
                if w.parent is None]

    def _ws_apply(self):
        keep = set(wsp.shown(self.workspace, self._ws_chosen()))
        for key in wsp.MODULE_KEYS:
            self._ws_show(key, key in keep)

    def _ws_chosen(self) -> dict:
        if not isinstance(getattr(self, 'ws_chosen', None), dict):
            self.ws_chosen = {}
        return self.ws_chosen

    # ------------------------------------------------- the workspaces

    def set_workspace(self, ws: str, show_map: bool | None = None):
        """Switch to a workspace (``data`` opens the data viewer and leaves
        the window as it is). ``show_map``: the image area's content when it
        is not the workspace's own (None: the plate map for HIGH
        THROUGHPUT, else the camera)."""
        if ws == 'data':
            self.open_data_viewer()
            return
        ws = wsp.layout_of(ws)
        if ws != 'plate' and getattr(self, 'fmap_active', False):
            # Leaving would close the wizard and lose the points set so far.
            self._set_status('Finish or cancel the focus map (wizard step 7) '
                             'first; "Show camera view" under the image shows '
                             'the camera')
            return
        if ws != 'plate' and getattr(self, 'wiz_active', False):
            self.wiz_close()
        self.workspace = ws
        self.view_mode = 'plate' if ws == 'plate' else 'single'
        self._ws_apply()
        big = (ws == 'plate') if show_map is None else bool(show_map)
        self.set_map_big(big and not self.no_plate_on)
        if ws != 'plate':
            self.live_refresh()
        self._set_status({
            'live': 'LIVE: the camera fills the image area; START takes '
                    'colours, tiles, z and times here',
            'plate': 'HIGH THROUGHPUT: the plate map fills the image area; '
                     'the wizard and the plate panels on the right',
            'dynamic': 'DYNAMIC: FRAP, FLIP, optogenetics and the fast '
                       'time-lapse at the place the stage is',
        }[ws] + ' ("Modules..." adds or removes panels)')
        self._ws_save_later()

    def _ws_save_later(self):
        # (settings are written by the app's own save, a moment later)
        saver = getattr(self, '_persist', None)
        if saver is not None:
            Clock.schedule_once(lambda dt: saver(), 0.5)

    # ------------------------------------------------ settings file

    def ws_to_settings(self) -> dict:
        return {'workspace': wsp.layout_of(self.workspace),
                'workspace_modules': self._ws_chosen()}

    def ws_from_settings(self, d: dict):
        self.ws_chosen = wsp.from_settings(d.get('workspace_modules'))
        self.workspace = wsp.layout_of(d.get('workspace'))

    # ------------------------------------------------ "Modules..."

    def ws_modules_open(self):
        """The list of modules of the workspace shown: each a switch."""
        ws = wsp.layout_of(self.workspace)
        box = BoxLayout(orientation='vertical', spacing=dp(6), padding=dp(6))
        box.add_widget(Label(
            text=f'Panels shown in {wsp.LABELS[ws]}. Each workspace keeps its '
                 f'own choice.', size_hint_y=None, height=dp(24),
            font_size='12sp'))
        grid = GridLayout(cols=2, spacing=dp(4), size_hint_y=None)
        grid.bind(minimum_height=grid.setter('height'))
        buttons = {}

        def paint():
            now = set(wsp.shown(ws, self._ws_chosen()))
            for k, b in buttons.items():
                b.background_color = ON if k in now else OFF
                b.text = ('[x]  ' if k in now else '[  ]  ') + wsp.TITLES[k]

        def flip(key):
            self.ws_chosen = wsp.toggled(ws, self._ws_chosen(), key)
            self._ws_apply()
            paint()
            self._ws_save_later()

        for column, head in (('left', 'Left column'), ('right', 'Right column')):
            grid.add_widget(Label(text=head, bold=True, size_hint_y=None,
                                  height=dp(22), font_size='12sp'))
            grid.add_widget(Label(size_hint_y=None, height=dp(22)))
            for key in wsp.MODULE_KEYS:
                if wsp.COLUMN[key] != column:
                    continue
                b = Factory.FlatButton(halign='left', valign='middle')
                b.bind(size=lambda inst, *_: setattr(inst, 'text_size',
                                                     (inst.width - dp(10), None)))
                b.bind(on_press=lambda inst, k=key: flip(k))
                buttons[key] = b
                grid.add_widget(b)
            if len([k for k in wsp.MODULE_KEYS if wsp.COLUMN[k] == column]) % 2:
                grid.add_widget(Label(size_hint_y=None, height=dp(28)))
        scroll = ScrollView(do_scroll_x=False)
        scroll.add_widget(grid)
        box.add_widget(scroll)
        row = BoxLayout(size_hint_y=None, height=dp(32), spacing=dp(6))
        popup = Popup(title=f'Modules: {wsp.LABELS[ws]}', content=box,
                      size_hint=(0.6, 0.75))

        def defaults(*_):
            self.ws_chosen = wsp.reset(ws, self._ws_chosen())
            self._ws_apply()
            paint()
            self._ws_save_later()
        b = Factory.FlatButton(text='Back to the defaults')
        b.bind(on_press=defaults)
        row.add_widget(b)
        b = Factory.AccentButton(text='Close')
        b.bind(on_press=lambda *_: popup.dismiss())
        row.add_widget(b)
        box.add_widget(row)
        paint()
        popup.open()
