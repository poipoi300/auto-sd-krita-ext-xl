from typing import Union

from krita import QComboBox, QHBoxLayout, Qt, QValidator, QCompleter, QStringListModel

from ..config import Config
from .misc import QLabel


class QOptionValidator(QValidator):
    def __init__(self, opts: set, *args, **kwargs):
        super(QOptionValidator, self).__init__(*args, **kwargs)
        self.opts = opts

    def validate(self, input, pos):
        if len(self.opts) < 2:
            return QValidator.Intermediate, input, pos
        elif input in self.opts:
            return QValidator.Acceptable, input, pos
        else:  # Allow partial matches while typing
            return QValidator.Intermediate, input, pos

    def fixup(self, input):
        return ""


class QSubstringCompleter(QCompleter):
    def __init__(self, options, parent=None):
        super().__init__(options, parent)
        self.setFilterMode(Qt.MatchContains)
        self.setCaseSensitivity(Qt.CaseInsensitive)
        self.setCompletionMode(QCompleter.PopupCompletion)


class QComboBoxLayout(QHBoxLayout):
    def __init__(
        self,
        cfg: Config,
        options_cfg: Union[str, list],
        selected_cfg: str,
        label: str = None,
        *args,
        allow_custom_value: bool = False,
        placeholder: str = "",
        **kwargs,
    ):
        """Layout for labelled QComboBox.

        Args:
            cfg (Config): Config to connect to.
            options_cfg (Union[str, list]): Config key to read available options from or list of options.
            selected_cfg (str): Config key to read/write selected option to.
            label (str, optional): Label, uses `selected_cfg` if None. Defaults to None.
            allow_custom_value (bool, optional): Allow arbitrary text not in options. Defaults to False.
            placeholder (str, optional): Placeholder text when unset. Defaults to "".
        """
        super(QComboBoxLayout, self).__init__(*args, **kwargs)

        # Used to connect to config stored in script
        self.cfg = cfg
        self.options_cfg = options_cfg
        self.selected_cfg = selected_cfg
        self.allow_custom_value = allow_custom_value
        self._items = set()
        self._opts = None
        self._syncing = False

        self.qlabel = QLabel(self.selected_cfg if label is None else label)
        self.qcombo = QComboBox()
        self.qcombo.view().setTextElideMode(Qt.ElideLeft)
        self.qcombo.setEditable(True)
        self.qcombo.setInsertPolicy(QComboBox.NoInsert)
        self.qcombo.setFocusPolicy(Qt.StrongFocus)
        self.qcombo.setMinimumWidth(10)
        if placeholder and self.qcombo.lineEdit() is not None:
            self.qcombo.lineEdit().setPlaceholderText(placeholder)
        self.completer = QSubstringCompleter([], self.qcombo)
        self.qcombo.setCompleter(self.completer)

        self.addWidget(self.qlabel)
        self.addWidget(self.qcombo)

    def _read_selected_raw(self):
        if self.cfg.model is None:
            if not self.cfg.contains(self.selected_cfg):
                return None
            if self.cfg(self.selected_cfg, None) is None:
                return None
            return self.cfg(self.selected_cfg, str)
        return self.cfg(self.selected_cfg)

    def cfg_init(self):
        opts = sorted(
            set(
                self.cfg(self.options_cfg, "QStringList")
                if isinstance(self.options_cfg, str)
                else self.options_cfg
            ),
            key=str.casefold,
        )

        # NOTE: assumes the None option will always be labelled as "None"
        if "None" in opts:
            opts.remove("None")
            opts.insert(0, "None")

        is_focused = self.qcombo.hasFocus()
        popup_visible = self.qcombo.view().isVisible()
        raw_val = self._read_selected_raw()
        target_text = "" if raw_val is None else str(raw_val)
        prev_displayed = self.qcombo.currentText()

        if opts != self._opts or self.qcombo.count() != len(opts):
            keep_text = prev_displayed if is_focused else target_text
            line_edit = self.qcombo.lineEdit()
            cursor_pos = line_edit.cursorPosition() if (is_focused and line_edit is not None) else None
            sel_start = line_edit.selectionStart() if (is_focused and line_edit is not None) else -1
            sel_len = len(line_edit.selectedText()) if (is_focused and line_edit is not None) else 0

            self._opts = list(opts)
            self._items = set(opts)
            self.completer.setModel(QStringListModel(opts, self.completer))
            self.qcombo.setValidator(
                None if self.allow_custom_value else QOptionValidator(self._items)
            )

            prev_blocked = self.qcombo.blockSignals(True)
            try:
                self.qcombo.clear()
                self.qcombo.addItems(opts)
                if raw_val is None and not is_focused:
                    self.qcombo.setCurrentIndex(-1)
                    self.qcombo.setEditText("")
                elif keep_text in self._items:
                    self.qcombo.setCurrentIndex(self.qcombo.findText(keep_text))
                else:
                    self.qcombo.setCurrentIndex(-1)
                    self.qcombo.setEditText(keep_text)
                if is_focused and line_edit is not None and cursor_pos is not None:
                    if sel_start >= 0 and sel_len > 0:
                        line_edit.setSelection(sel_start, sel_len)
                    else:
                        line_edit.setCursorPosition(min(cursor_pos, len(line_edit.text())))
            finally:
                self.qcombo.blockSignals(prev_blocked)

            if not is_focused and self.qcombo.currentText() != prev_displayed:
                self._syncing = True
                try:
                    self.qcombo.currentTextChanged.emit(self.qcombo.currentText())
                finally:
                    self._syncing = False
            return

        if not is_focused and not popup_visible:
            self._syncing = True
            try:
                if raw_val is None:
                    if self.qcombo.currentIndex() != -1 or self.qcombo.currentText() != "":
                        self.qcombo.setCurrentIndex(-1)
                        self.qcombo.setEditText("")
                elif self.qcombo.currentText() != target_text:
                    if target_text in self._items:
                        self.qcombo.setCurrentIndex(self.qcombo.findText(target_text))
                    else:
                        self.qcombo.setCurrentIndex(-1)
                        self.qcombo.setEditText(target_text)
            finally:
                self._syncing = False

    def cfg_connect(self):
        def _on_edit_text_changed(text):
            if self._syncing:
                return
            self.cfg.set(self.selected_cfg, text)

        self.qcombo.editTextChanged.connect(_on_edit_text_changed)
