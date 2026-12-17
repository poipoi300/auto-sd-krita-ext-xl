"""Exercise the generation dockers and requests against a loopback stub."""

import pytest
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtGui import QColor, QImage
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QFileDialog

from krita_diff.client import Client
from krita_diff.pages.img2img import Img2ImgPage
from krita_diff.pages.inpaint import InpaintPage
from krita_diff.pages.txt2img import Txt2ImgPage
from krita_diff.script import script
from krita_diff.utils import b64_to_img
from test_scripts_issue3 import (
    _make_cfg, _wait_for_requests, isolated_qsettings, loopback_server,
)


CAPABILITIES = {
    "models": ["synthetic-line [12345678]"],
    "modules": ["none", "lineart"],
    "modes": ["txt2img", "img2img", "inpaint"],
}


def patch_image(color):
    image = QImage(8, 8, QImage.Format_RGBA8888)
    image.fill(QColor(color))
    return image


@pytest.fixture
def controls(qapp, loopback_server, isolated_qsettings, monkeypatch):
    cfg, ext_cfg = _make_cfg(isolated_qsettings[0])
    cfg.set("base_url", loopback_server.base_url)
    client = Client(cfg, ext_cfg)
    monkeypatch.setattr(script, "cfg", cfg, raising=False)
    monkeypatch.setattr(script, "ext_cfg", ext_cfg, raising=False)
    monkeypatch.setattr(script, "client", client, raising=False)

    pages = [page_type() for page_type in (Txt2ImgPage, Img2ImgPage, InpaintPage)]
    for page in pages:
        page.cfg_init()
        page.cfg_connect()
        page.show()
    qapp.processEvents()
    try:
        yield client, *(page.controlnet for page in pages)
    finally:
        for page in pages:
            page.close()
            page.deleteLater()
        qapp.processEvents()


def test_controls_and_payloads_follow_backend_capability(
    controls, qapp, loopback_server, tmp_path, monkeypatch,
):
    client, txt, img, inpaint = controls
    source = patch_image("#56a7be")
    mask = patch_image("#73cbd1")

    def refresh():
        client.get_config()
        _wait_for_requests(client, qapp)

    def post(mode):
        count = len(loopback_server.received_posts)
        callback = lambda _response: None
        if mode == "txt2img":
            assert client.post_txt2img(callback, 8, 8, False)
        elif mode == "img2img":
            assert client.post_img2img(callback, source, None, False)
        else:
            assert client.post_inpaint(callback, source, mask, False)
        _wait_for_requests(client, qapp)
        assert len(loopback_server.received_posts) == count + 1
        return loopback_server.received_posts[-1][1]

    def enable(widget):
        QTest.mouseClick(widget.enabled, Qt.LeftButton, pos=QPoint(7, widget.enabled.height() // 2))
        widget.model.setCurrentIndex(widget.model.findData(CAPABILITIES["models"][0]))
        widget.module.setCurrentIndex(widget.module.findData("lineart"))
        widget.weight.setValue(0.7)

    refresh()
    assert client.is_connected and all(widget.isHidden() for widget in (txt, img, inpaint))
    assert "controlnet" not in post("txt2img")

    loopback_server.config_payload["controlnet"] = CAPABILITIES
    refresh()
    assert all(widget.isVisible() and not widget.enabled.isChecked() for widget in (txt, img, inpaint))
    assert all("controlnet" not in post(mode) for mode in CAPABILITIES["modes"])

    enable(txt)
    status = []
    client.status.connect(status.append)
    assert not client.post_txt2img(lambda _: None, 8, 8, False)
    assert "choose an image" in status[-1]

    path = tmp_path / "synthetic-patch.png"
    color = QColor("#6d19a3")
    assert patch_image(color.name()).save(str(path))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(path), "Images"))
    QTest.mouseClick(txt.choose_btn, Qt.LeftButton)
    assert txt.image_label.text() == path.name
    refresh()
    assert txt.enabled.isChecked() and txt.weight.value() == 0.7
    unit = post("txt2img")["controlnet"]
    assert unit == {"enabled": True, "model": CAPABILITIES["models"][0],
                    "module": "lineart", "weight": 0.7, "image": unit["image"]}
    assert b64_to_img(unit["image"]).pixelColor(0, 0) == color
    QTest.mouseClick(txt.clear_btn, Qt.LeftButton)
    assert not client.post_txt2img(lambda _: None, 8, 8, False)
    QTest.mouseClick(txt.enabled, Qt.LeftButton, pos=QPoint(7, txt.enabled.height() // 2))
    assert "controlnet" not in post("txt2img")

    for widget, mode in ((img, "img2img"), (inpaint, "inpaint")):
        enable(widget)
        payload = post(mode)
        assert "image" not in payload["controlnet"]
        assert ("mask_img" in payload) == (mode == "inpaint")
        assert b64_to_img(payload["src_img"]).pixelColor(0, 0) == source.pixelColor(0, 0)
        if mode == "inpaint":
            assert b64_to_img(payload["mask_img"]).pixelColor(0, 0) == mask.pixelColor(0, 0)

    client.cfg.set("just_use_yaml", True)
    assert "controlnet" not in post("img2img")
    client.cfg.set("just_use_yaml", False)
    loopback_server.config_payload["controlnet"] = {**CAPABILITIES, "models": []}
    refresh()
    assert all(widget.isHidden() and not widget.enabled.isChecked() for widget in (txt, img, inpaint))
    assert "controlnet" not in post("inpaint")


def test_open_dockers_for_the_same_mode_stay_in_sync(controls, qapp, loopback_server):
    from PyQt5.QtWidgets import QWidget
    from krita_diff.widgets.controlnet import ControlNetWidget

    client, _, first, _ = controls
    loopback_server.config_payload["controlnet"] = CAPABILITIES
    client.get_config()
    _wait_for_requests(client, qapp)
    parent = QWidget()
    second = ControlNetWidget(client, "img2img", parent)
    try:
        parent.show()
        qapp.processEvents()
        first.enabled.click()
        first.model.setCurrentIndex(first.model.findData(CAPABILITIES["models"][0]))
        first.module.setCurrentIndex(first.module.findData("lineart"))
        first.weight.setValue(0.5)
        assert second.enabled.isChecked()
        assert second.model.currentData() == CAPABILITIES["models"][0]
        assert second.module.currentData() == "lineart"
        assert second.weight.value() == 0.5
        second.enabled.click()
        assert not first.enabled.isChecked()
    finally:
        parent.close()
        parent.deleteLater()
        qapp.processEvents()
