"""wizard_layout.py - the window while the experiment wizard is open.

The window keeps ONE arrangement, with or without the wizard (owner's
decision, 2026-12-15, taking back the rearrangement of 2026-12-11, which
put the plate map in the left column and the camera in the middle):

- LEFT: the controls, as always (LIVE CHANNEL, Channel settings, ...);
- CENTRE: the plate map or the camera view, switched there ("Show camera
  view" / "Show plate map" under the image, PLATE / SINGLE VIEW at the top);
- RIGHT: the wizard.

All the wizard does to the window is make its own column wide enough not
to be cramped, and put the width back when it closes. Nothing is moved
between columns. Mixed into the application class.
"""

from __future__ import annotations

from kivy.core.window import Window
from kivy.properties import BooleanProperty

# Share of the window width the wizard's column gets at least.
RIGHT_SHARE = 0.30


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
        right = self.root.ids.get('right_split')
        if right is None:
            return
        self._wiz_saved = {'right_w': right.width}
        right.width = max(right.width, Window.width * RIGHT_SHARE)
        self.wiz_layout_on = True

    # ------------------------------------------------------------- undo

    def _wiz_layout_undo(self):
        saved = getattr(self, '_wiz_saved', None)
        self.wiz_layout_on = False
        self._wiz_saved = None
        right = self.root.ids.get('right_split')
        if saved and right is not None:
            right.width = saved['right_w']
