"""Live Preview docker page, with the same scroll-area wrapper Krita uses."""

import pytest
from PyQt5.QtCore import QBuffer, QByteArray, QIODevice, QPoint
from PyQt5.QtGui import QColor, QImage
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QAbstractScrollArea, QScrollArea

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
    label = getattr(page.preview, "image_label", page.preview)
    assert label.pixmap().width() == IMAGE_SIZE


def test_interrupt_button_stays_visible_with_large_image(docker):
    area, page = docker
    assert page.interrupt_btn.isVisible()
    assert area.verticalScrollBar().maximum() == 0
    top = page.interrupt_btn.mapTo(area.viewport(), QPoint(0, 0)).y()
    assert 0 <= top < area.viewport().height()


def scroll_positions(area, page):
    """Every scroll position in the docker, whatever widget the preview is."""
    bars = [area.horizontalScrollBar(), area.verticalScrollBar()]
    if isinstance(page.preview, QAbstractScrollArea):
        bars += [page.preview.horizontalScrollBar(), page.preview.verticalScrollBar()]
    return [bar.value() for bar in bars]


def test_touch_drag_pans_preview(docker, touch_device):
    area, page = docker
    viewport = getattr(page.preview, "viewport", lambda: page.preview)()
    start = viewport.rect().center()
    end = start - QPoint(60, 80)

    QTest.touchEvent(viewport, touch_device).press(0, start).commit()
    QTest.touchEvent(viewport, touch_device).move(0, end).commit()
    QTest.touchEvent(viewport, touch_device).release(0, end).commit()

    assert scroll_positions(area, page) != [0, 0]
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
