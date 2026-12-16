"""Live Preview docker page, with the same scroll-area wrapper Krita uses."""

import pytest
from PyQt5.QtCore import QBuffer, QByteArray, QIODevice, QPoint
from PyQt5.QtGui import QColor, QImage
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QScrollArea

from krita_diff.pages.preview import PreviewPage
from krita_diff.script import script

IMAGE_SIZE = 1024


def encoded_png(size=IMAGE_SIZE):
    image = QImage(size, size, QImage.Format_RGB32)
    image.fill(QColor("orange"))
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(data.toBase64()).decode("ascii")


@pytest.fixture
def docker(qapp, touch_device):
    # Mirrors docker.create_docker(): the page sits in a resizable QScrollArea.
    page = PreviewPage()
    page.cfg_connect()
    area = QScrollArea()
    area.setWidget(page)
    area.setWidgetResizable(True)
    area.resize(320, 480)
    area.show()
    assert QTest.qWaitForWindowExposed(area)
    script.progress_update.emit({"current_image": encoded_png()})
    QTest.qWait(50)  # let the layouts and scroll ranges settle
    yield area, page
    area.close()
    area.deleteLater()


def test_progress_image_is_shown(docker):
    _, page = docker
    assert page.preview.canvas.pixmap.width() == IMAGE_SIZE


def test_interrupt_button_stays_visible_with_large_image(docker):
    area, page = docker
    assert page.interrupt_btn.isVisible()
    assert area.verticalScrollBar().maximum() == 0
    top = page.interrupt_btn.mapTo(area.viewport(), QPoint(0, 0)).y()
    assert 0 <= top < area.viewport().height()


def test_preview_fills_the_docker(docker):
    area, page = docker
    assert page.preview.height() > area.viewport().height() * 0.75


def test_touch_drag_pans_preview(docker, touch_device):
    _, page = docker
    viewport = page.preview.viewport()
    start = viewport.rect().center()
    end = start - QPoint(60, 80)

    QTest.touchEvent(viewport, touch_device).press(0, start).commit()
    QTest.touchEvent(viewport, touch_device).move(0, end).commit()
    QTest.touchEvent(viewport, touch_device).release(0, end).commit()

    assert page.preview.horizontalScrollBar().value() == 60
    assert page.preview.verticalScrollBar().value() == 80


def test_pinch_zoom_survives_next_progress_image(docker, touch_device):
    _, page = docker
    viewport = page.preview.viewport()
    c = viewport.rect().center()
    left, right = c - QPoint(40, 0), c + QPoint(40, 0)

    QTest.touchEvent(viewport, touch_device).press(0, left).press(1, right).commit()
    left, right = c - QPoint(80, 0), c + QPoint(80, 0)
    QTest.touchEvent(viewport, touch_device).move(0, left).move(1, right).commit()
    QTest.touchEvent(viewport, touch_device).release(0, left).release(1, right).commit()
    assert page.preview.zoom() == pytest.approx(2.0)
    scroll = page.preview.horizontalScrollBar().value()

    script.progress_update.emit({"current_image": encoded_png()})

    assert page.preview.zoom() == pytest.approx(2.0)
    assert page.preview.horizontalScrollBar().value() == scroll


def test_two_finger_pan_does_not_scroll_outer_docker(docker, touch_device):
    """When the docker is small enough to scroll, two fingers still pan the image."""
    area, page = docker
    page.status_bar.set_status("Generating step 10 of 20 with a long status message")
    area.resize(200, 180)
    QTest.qWait(50)
    assert area.verticalScrollBar().maximum() > 0

    page.preview.verticalScrollBar().setValue(300)
    vp = page.preview.viewport()
    origin = vp.mapTo(area, QPoint(0, 0))
    visible_bottom = min(origin.y() + vp.height(), area.viewport().height())
    y = (origin.y() + visible_bottom) // 2
    p1 = QPoint(origin.x() + 40, y)
    p2 = QPoint(origin.x() + 100, y)
    assert area.childAt(p1) is page.preview.canvas
    assert area.childAt(p2) is page.preview.canvas

    QTest.touchEvent(area, touch_device).press(0, p1).press(1, p2).commit()
    QTest.touchEvent(area, touch_device).move(0, p1 - QPoint(0, 15)).move(
        1, p2 - QPoint(0, 15)
    ).commit()
    QTest.touchEvent(area, touch_device).release(0, p1 - QPoint(0, 15)).release(
        1, p2 - QPoint(0, 15)
    ).commit()

    assert page.preview.verticalScrollBar().value() == 315
    assert area.verticalScrollBar().value() == 0
