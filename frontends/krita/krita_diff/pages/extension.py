from functools import partial
from typing import List

from krita import QVBoxLayout, QWidget

from ..config import Config
from ..script import script
from ..utils import (
    dedup_preserve_order,
    get_ext_key,
    normalize_ext_opts,
    normalize_range_meta,
    parse_ext_meta,
)
from ..widgets import (
    QCheckBox,
    QComboBoxLayout,
    QLineEditLayout,
    QMultiCheckBoxLayout,
    QSpinBoxLayout,
)


class ExtWidget(QWidget):
    def __init__(self, ext_cfg: Config, ext_type: str, ext_name: str, *args, **kwargs):
        """Dynamically create form for script based on metadata.

        Args:
            ext_cfg (Config): Config object to get metadata from.
            ext_type (str): Whether metadata is in "scripts_txt2img", "scripts_img2img" or "scripts_inpaint"
            ext_name (str): Name of script.
        """
        super(ExtWidget, self).__init__(*args, **kwargs)

        get_key = partial(get_ext_key, ext_type, ext_name)
        meta: List[dict] = parse_ext_meta(ext_cfg(get_key()))

        layout = QVBoxLayout()
        self.widgets = []
        for i, o in enumerate(meta):
            w = None
            k = get_key(i)
            widget_type = o.get("type")
            if widget_type == "range":
                min_val, max_val, step_val, _ = normalize_range_meta(o)
                w = QSpinBoxLayout(
                    ext_cfg,
                    k,
                    label=o.get("label"),
                    min=min_val,
                    max=max_val,
                    step=step_val,
                )
            elif widget_type == "combo":
                w = QComboBoxLayout(ext_cfg, normalize_ext_opts(o.get("opts")), k, label=o.get("label"))
            elif widget_type == "text":
                w = QLineEditLayout(ext_cfg, k, o.get("label"))
            elif widget_type == "checkbox":
                w = QCheckBox(ext_cfg, k, o.get("label"))
            elif widget_type == "multiselect":
                w = QMultiCheckBoxLayout(ext_cfg, normalize_ext_opts(o.get("opts")), k, o.get("label"))
            else:
                continue
            self.widgets.append(w)
            if isinstance(w, QWidget):
                layout.addWidget(w)
            else:
                layout.addLayout(w)
        self.setLayout(layout)

    def cfg_init(self):
        for w in self.widgets:
            try:
                w.cfg_init()
            except (TypeError, ValueError):
                pass  # Stale ext_cfg value recovers on initial sync or metadata update.

    def cfg_connect(self):
        for w in self.widgets:
            try:
                w.cfg_connect()
            except (TypeError, ValueError):
                pass  # Invalid config should resolve itself on next sync.


class ExtSectionLayout(QVBoxLayout):
    def __init__(self, cfg_prefix: str, *args, **kwargs):
        super(ExtSectionLayout, self).__init__(*args, **kwargs)

        self.dropdown = QComboBoxLayout(
            script.cfg,
            f"{cfg_prefix}_script_list",
            f"{cfg_prefix}_script",
            label="Scripts:",
        )
        self.addLayout(self.dropdown)

        self.ext_type = f"scripts_{cfg_prefix}"
        self.ext_names = partial(script.cfg, f"{cfg_prefix}_script_list", "QStringList")
        self.ext_widgets = {}
        self._ext_meta_snapshot = {}

    def _current_meta_snapshot(self):
        names = dedup_preserve_order(self.ext_names())
        return {
            ext_name: script.ext_cfg(get_ext_key(self.ext_type, ext_name))
            for ext_name in names
        }

    def _clear_ext_widgets(self):
        """Properly delete all existing extension widgets."""
        while len(self.ext_widgets) > 0:
            _, widget = self.ext_widgets.popitem()
            self.removeWidget(widget)
            widget.setParent(None)
            widget.deleteLater()

    def _init_ext_widgets(self, snapshot=None):
        """Inits the UI, can be called multiple times if the ext scripts available changed."""
        self._clear_ext_widgets()
        if snapshot is None:
            snapshot = self._current_meta_snapshot()
        for ext_name in snapshot:
            widget = ExtWidget(script.ext_cfg, self.ext_type, ext_name)
            widget.setVisible(False)
            self.addWidget(widget)
            self.ext_widgets[ext_name] = widget
            widget.cfg_init()
            widget.cfg_connect()
        self._ext_meta_snapshot = snapshot

    def cfg_init(self):
        self.dropdown.cfg_init()
        snapshot = self._current_meta_snapshot()
        if (
            set(snapshot.keys()) != set(self.ext_widgets.keys())
            or snapshot != self._ext_meta_snapshot
        ):
            self._init_ext_widgets(snapshot)
        else:
            for widget in self.ext_widgets.values():
                widget.cfg_init()
        self._update(self.dropdown.qcombo.currentText())

    def cfg_connect(self):
        self.dropdown.cfg_connect()
        self.dropdown.qcombo.currentTextChanged.connect(lambda s: self._update(s))
        self._update(self.dropdown.qcombo.currentText())

    def _update(self, selected):
        """Updates which extension widget is visible without dropping focus on active panel."""
        target = self.ext_widgets.get(selected, None) if selected != "None" else None
        for w in self.ext_widgets.values():
            should_show = w is target
            if w.isHidden() == should_show:
                w.setVisible(should_show)
