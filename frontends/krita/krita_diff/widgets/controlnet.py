from functools import partial
from pathlib import Path

from krita import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QImage, QLabel, QPushButton, QSignalBlocker, QVBoxLayout, QWidget, Qt,
)

from ..client import Client


class ControlNetWidget(QWidget):
    def __init__(self, client: Client, mode: str, parent: QWidget):
        super().__init__(parent)
        self.client = client
        self.mode = mode
        self.settings = client.controlnet_settings[mode]
        self.options = None

        self.enabled = QCheckBox("Enable ControlNet")
        self.model = QComboBox()
        self.module = QComboBox()
        for combo in (self.model, self.module):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)

        self.weight = QDoubleSpinBox()
        self.weight.setRange(0.0, 2.0)
        self.weight.setSingleStep(0.05)
        self.weight.setValue(self.settings.weight)

        self.image_label = QLabel()
        self.image_label.setTextFormat(Qt.PlainText)
        self.image_label.setWordWrap(True)
        self.choose_btn = QPushButton("Choose image…")
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setToolTip("Clear the ControlNet image")
        image_buttons = QHBoxLayout()
        image_buttons.addWidget(self.choose_btn)
        image_buttons.addWidget(self.clear_btn)

        self.fields = QWidget()
        form = QFormLayout(self.fields)
        form.setContentsMargins(12, 0, 0, 6)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.addRow("Model:", self.model)
        form.addRow("Preprocessor:", self.module)
        form.addRow("Weight:", self.weight)
        form.addRow("Image:", self.image_label)
        form.addRow("", image_buttons)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.enabled)
        layout.addWidget(self.fields)

        self.enabled.toggled.connect(partial(self._set_option, "enabled"))
        self.model.currentIndexChanged.connect(lambda _: self._set_option("model", self.model.currentData() or ""))
        self.module.currentIndexChanged.connect(lambda _: self._set_option("module", self.module.currentData() or ""))
        self.weight.valueChanged.connect(partial(self._set_option, "weight"))
        self.choose_btn.clicked.connect(self._choose_image)
        self.clear_btn.clicked.connect(self._clear_image)
        client.controlnet_updated.connect(self.refresh)
        self.refresh()

    def refresh(self):
        options = self.client.controlnet_options(self.mode)
        self.setVisible(options is not None and not self.client.cfg("just_use_yaml", bool))
        with QSignalBlocker(self.model), QSignalBlocker(self.module):
            if options != self.options:
                models, modules = options or ((), ())
                self._fill_choices(self.model, "Select a model", models)
                self._fill_choices(self.module, "Select a preprocessor", modules)
                self.options = options
            self.model.setCurrentIndex(max(0, self.model.findData(self.settings.model)))
            self.module.setCurrentIndex(max(0, self.module.findData(self.settings.module)))
        with QSignalBlocker(self.enabled), QSignalBlocker(self.weight):
            self.enabled.setChecked(self.settings.enabled)
            if self.weight.value() != self.settings.weight:
                self.weight.setValue(self.settings.weight)
        self.fields.setVisible(self.settings.enabled)
        self._refresh_image_label()

    @staticmethod
    def _fill_choices(combo, placeholder, values):
        combo.clear()
        combo.addItem(placeholder, "")
        for value in values:
            combo.addItem(value, value)

    def _set_option(self, name, value):
        setattr(self.settings, name, value)
        self.client.controlnet_updated.emit()

    def _refresh_image_label(self):
        fallback = {
            "txt2img": "Image required",
            "img2img": "Use source image",
            "inpaint": "Use inpaint source image",
        }[self.mode]
        self.image_label.setText(self.settings.image_name or fallback)
        self.clear_btn.setEnabled(self.settings.image is not None)

    def _choose_image(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Choose a ControlNet image", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if not filename:
            return
        image = QImage(filename)
        if image.isNull():
            self.client.status.emit("ControlNet: could not read the image.")
            return
        self.settings.image = image
        self.settings.image_name = Path(filename).name
        self.client.controlnet_updated.emit()

    def _clear_image(self):
        self.settings.image = None
        self.settings.image_name = ""
        self.client.controlnet_updated.emit()
