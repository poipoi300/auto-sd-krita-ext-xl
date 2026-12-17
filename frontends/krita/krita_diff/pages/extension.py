from decimal import Decimal
from functools import partial
import html
from math import isfinite
from typing import List

from krita import QLabel as QtLabel
from krita import QSizePolicy, Qt, QVBoxLayout, QWidget

from ..config import Config
from ..script import script
from ..utils import (
    dedup_preserve_order,
    get_ext_arg_issue,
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


def _make_notice_label(text: str = "") -> QtLabel:
    lbl = QtLabel()
    # RichText + html.escape avoids Qt5's QTBUG-37673 PlainText word-wrap clipping while staying XSS/markup-safe
    lbl.setTextFormat(Qt.RichText)
    lbl.setWordWrap(True)
    lbl.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
    lbl.setText(html.escape(text, quote=False))
    return lbl


class ExtWidget(QWidget):
    def __init__(self, ext_cfg: Config, ext_type: str, ext_name: str, *args, **kwargs):
        """Dynamically create form for script based on metadata.

        Args:
            ext_cfg (Config): Config object to get metadata from.
            ext_type (str): Whether metadata is in "scripts_txt2img", "scripts_img2img" or "scripts_inpaint"
            ext_name (str): Name of script.
        """
        super(ExtWidget, self).__init__(*args, **kwargs)

        self.ext_cfg = ext_cfg
        self.ext_type = ext_type
        self.ext_name = ext_name
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

        get_key = partial(get_ext_key, ext_type, ext_name)
        meta: List[dict] = parse_ext_meta(ext_cfg(get_key()))

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.widgets = []
        self.notice_labels = []
        self._arg_warnings = []

        if meta and meta[0].get("unavailable_script"):
            notice = _make_notice_label(
                meta[0].get("reason") or f"Script '{ext_name}' is unavailable on this backend."
            )
            self.notice_labels.append(notice)
            layout.addWidget(notice)
            self.setLayout(layout)
            return

        for i, o in enumerate(meta):
            if o.get("supported") is False:
                label = o.get("label") or f"Argument #{i + 1}"
                component = o.get("component") or "control"
                notice = _make_notice_label(
                    f"{label} ({component}): not configurable in Krita; backend default will be used."
                )
                self.notice_labels.append(notice)
                layout.addWidget(notice)
                continue

            widget_type = o.get("type")
            if widget_type == "None" or o.get("use_backend_default"):
                continue

            w = None
            k = get_key(i)
            warning_label = None
            if widget_type == "range":
                min_val, max_val, step_val, is_int = normalize_range_meta(o)
                decimals = None
                if not is_int:
                    precision = [
                        -Decimal(str(value)).as_tuple().exponent
                        for value in (min_val, max_val, step_val, o.get("val"))
                        if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)
                    ]
                    decimals = max([2, *precision])
                w = QSpinBoxLayout(
                    ext_cfg,
                    k,
                    label=o.get("label"),
                    min=min_val,
                    max=max_val,
                    step=step_val,
                    is_integer=is_int,
                    decimals=decimals,
                )
            elif widget_type == "combo":
                opts = normalize_ext_opts(o.get("opts"))
                placeholder = (
                    f"Select {o.get('label') or 'option'}..."
                    if o.get("default_available") is False
                    else ""
                )
                w = QComboBoxLayout(
                    ext_cfg,
                    opts,
                    k,
                    label=o.get("label"),
                    allow_custom_value=bool(o.get("allow_custom_value", False)),
                    placeholder=placeholder,
                )
                if (opts and not o.get("allow_custom_value")) or o.get("default_available") is False:
                    warning_label = _make_notice_label("")
                    warning_label.setVisible(False)
                    self._arg_warnings.append((i, o, w, warning_label))
            elif widget_type == "text":
                w = QLineEditLayout(ext_cfg, k, o.get("label"))
            elif widget_type == "checkbox":
                w = QCheckBox(ext_cfg, k, o.get("label"))
            elif widget_type == "multiselect":
                opts = normalize_ext_opts(o.get("opts"))
                if o.get("allow_custom_value"):
                    selected = ext_cfg(k, None)
                    if isinstance(selected, str):
                        selected = [selected]
                    opts = dedup_preserve_order([*opts, *normalize_ext_opts(selected)])
                w = QMultiCheckBoxLayout(ext_cfg, opts, k, o.get("label"))
                if (opts and not o.get("allow_custom_value")) or o.get("default_available") is False:
                    warning_label = _make_notice_label("")
                    warning_label.setVisible(False)
                    self._arg_warnings.append((i, o, w, warning_label))
            else:
                continue

            self.widgets.append(w)
            if isinstance(w, QWidget):
                layout.addWidget(w)
            else:
                layout.addLayout(w)
            if warning_label is not None:
                self.notice_labels.append(warning_label)
                layout.addWidget(warning_label)

        self.setLayout(layout)

    def update_warnings(self):
        changed = False
        for idx, entry, _widget, warning_label in self._arg_warnings:
            issue = get_ext_arg_issue(
                self.ext_cfg, self.ext_type, self.ext_name, idx, entry
            )
            if issue:
                formatted = f"<b>Warning:</b> {html.escape(issue, quote=False)}"
                if warning_label.text() != formatted or warning_label.isHidden():
                    warning_label.setText(formatted)
                    warning_label.setVisible(True)
                    warning_label.updateGeometry()
                    changed = True
            else:
                if warning_label.text() != "" or not warning_label.isHidden():
                    warning_label.setText("")
                    warning_label.setVisible(False)
                    warning_label.updateGeometry()
                    changed = True
        if changed:
            if self.layout() is not None:
                self.layout().activate()
            self.updateGeometry()

    def cfg_init(self):
        for w in self.widgets:
            try:
                w.cfg_init()
            except (TypeError, ValueError):
                pass  # Stale ext_cfg value recovers on initial sync or metadata update.
        self.update_warnings()

    def cfg_connect(self):
        for w in self.widgets:
            try:
                w.cfg_connect()
            except (TypeError, ValueError):
                pass  # Invalid config should resolve itself on next sync.
        for _idx, _entry, widget, _warning_label in self._arg_warnings:
            if isinstance(widget, QComboBoxLayout):
                widget.qcombo.editTextChanged.connect(lambda _t: self.update_warnings())
            elif isinstance(widget, QMultiCheckBoxLayout):
                for box in widget.qcheckboxes:
                    box.toggled.connect(lambda _checked: self.update_warnings())
        self.update_warnings()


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
