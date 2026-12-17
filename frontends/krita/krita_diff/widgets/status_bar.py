import html

from ..defaults import (
    STATE_DONE,
    STATE_INIT,
    STATE_INTERRUPT,
    STATE_READY,
    STATE_URLERROR,
)
from .misc import QLabel


class StatusBar(QLabel):
    def __init__(self, *args, **kwargs):
        super(StatusBar, self).__init__(*args, **kwargs)
        self._last_status = ""
        self.set_status(STATE_INIT)

    def set_status(self, s):
        text = str(s)
        if text == STATE_READY and not (
            self._last_status.startswith(STATE_URLERROR)
            or self._last_status.startswith("Backend error")
        ):
            return
        if text == STATE_DONE and self._last_status == STATE_INTERRUPT:
            return

        self._last_status = text
        self.setText(f"<b>Status:</b> {html.escape(text, quote=False)}")
