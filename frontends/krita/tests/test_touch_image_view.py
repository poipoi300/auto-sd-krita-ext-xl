import pytest
from PyQt5.QtCore import QEvent, QObject, QPoint, QPointF, Qt
from PyQt5.QtGui import QColor, QPixmap, QWheelEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from krita_diff.widgets.image_view import MAX_ZOOM, MIN_ZOOM, TouchImageView

VIEW_SIZE = 300
IMAGE_SIZE = 1000


def make_pixmap(size=IMAGE_SIZE):
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor("teal"))
    return pixmap


@pytest.fixture
def view(qapp, touch_device):
    view = TouchImageView()
    view.resize(VIEW_SIZE, VIEW_SIZE)
    view.setPixmap(make_pixmap())
    view.show()
    assert QTest.qWaitForWindowExposed(view)
    yield view
    view.close()
    view.deleteLater()


def scroll(view):
    return QPoint(view.horizontalScrollBar().value(), view.verticalScrollBar().value())


def touch(view, device):
    return QTest.touchEvent(view.viewport(), device)


def gesture(view, device, *frames):
    """Touch fingers down at frames[0], move through each frame, lift.

    Each frame lists one (x, y) viewport position per finger.
    """
    first, *rest = frames
    sequence = touch(view, device)
    for finger, (x, y) in enumerate(first):
        sequence.press(finger, QPoint(x, y))
    sequence.commit()
    for frame in rest:
        sequence = touch(view, device)
        for finger, (x, y) in enumerate(frame):
            sequence.move(finger, QPoint(x, y))
        sequence.commit()
    sequence = touch(view, device)
    for finger, (x, y) in enumerate(frames[-1]):
        sequence.release(finger, QPoint(x, y))
    sequence.commit()


def image_point_at(view, viewport_point):
    """Image pixel under a viewport point, in unzoomed image coordinates."""
    label_point = view.image_label.mapFrom(view.viewport(), viewport_point)
    return QPointF(label_point) / view.zoom()


class EventCounter(QObject):
    def __init__(self, types):
        super().__init__()
        self.types = types
        self.count = 0

    def eventFilter(self, obj, event):
        if event.type() in self.types:
            self.count += 1
        return False


def test_one_finger_drag_pans(view, touch_device):
    view.horizontalScrollBar().setValue(300)
    view.verticalScrollBar().setValue(300)

    gesture(view, touch_device, [(200, 200)], [(150, 120)], [(100, 40)])

    # Content follows the finger: dragging up-left scrolls down-right.
    assert scroll(view) == QPoint(400, 460)
    assert view.zoom() == 1.0


def test_touch_is_consumed_without_synthesized_mouse(view, touch_device):
    counter = EventCounter({QEvent.MouseButtonPress, QEvent.MouseMove})
    QApplication.instance().installEventFilter(counter)
    try:
        gesture(view, touch_device, [(150, 150)], [(100, 100)])
    finally:
        QApplication.instance().removeEventFilter(counter)
    assert counter.count == 0


def test_pinch_zooms_around_fingers(view, touch_device):
    view.horizontalScrollBar().setValue(200)
    view.verticalScrollBar().setValue(200)
    centre = QPoint(150, 150)
    before = image_point_at(view, centre)

    gesture(
        view,
        touch_device,
        [(100, 150), (200, 150)],
        [(75, 150), (225, 150)],
        [(50, 150), (250, 150)],
    )

    assert view.zoom() == pytest.approx(2.0)
    assert view.image_label.size().width() == 2 * IMAGE_SIZE
    after = image_point_at(view, centre)
    assert after.x() == pytest.approx(before.x(), abs=1)
    assert after.y() == pytest.approx(before.y(), abs=1)


def test_two_finger_drag_pans_without_zooming(view, touch_device):
    view.horizontalScrollBar().setValue(300)
    view.verticalScrollBar().setValue(300)

    gesture(view, touch_device, [(100, 150), (200, 150)], [(60, 110), (160, 110)])

    assert view.zoom() == pytest.approx(1.0)
    assert scroll(view) == QPoint(340, 340)


def test_adding_a_finger_does_not_jump(view, touch_device):
    view.horizontalScrollBar().setValue(300)
    view.verticalScrollBar().setValue(300)

    touch(view, touch_device).press(0, QPoint(100, 100)).commit()
    # Qt 5's QTest gives stationary points no position, so "move" in place.
    touch(view, touch_device).move(0, QPoint(100, 100)).press(
        1, QPoint(250, 250)
    ).commit()
    assert scroll(view) == QPoint(300, 300)
    assert view.zoom() == 1.0

    # Lifting one finger then moving the other pans from where it is.
    touch(view, touch_device).move(0, QPoint(100, 100)).release(
        1, QPoint(250, 250)
    ).commit()
    touch(view, touch_device).move(0, QPoint(90, 90)).commit()
    touch(view, touch_device).release(0, QPoint(90, 90)).commit()
    assert scroll(view) == QPoint(310, 310)
    assert view.zoom() == 1.0


@pytest.mark.parametrize(
    "start, end, expected",
    [((50, 250), (149, 151), MIN_ZOOM), ((140, 160), (0, 300), MAX_ZOOM)],
)
def test_pinch_zoom_is_clamped(view, touch_device, start, end, expected):
    gesture(
        view,
        touch_device,
        [(start[0], 150), (start[1], 150)],
        [(end[0], 150), (end[1], 150)],
    )
    assert view.zoom() == pytest.approx(expected)


def test_subpixel_moves_accumulate(view):
    """Slow drags on high-resolution touchscreens report fractional moves.

    PyQt5 cannot build touch points with fractional positions, so this
    drives the gesture tracker directly.
    """
    view.horizontalScrollBar().setValue(300)
    origin = QPointF(400.0, 400.0)

    view._track_touch([origin])
    for step in range(1, 11):
        view._track_touch([origin - QPointF(0.4 * step, 0)])
    view._track_touch([])

    assert view.horizontalScrollBar().value() == 304


def test_new_image_keeps_zoom_and_scroll(view):
    view.set_zoom(2.0)
    view.horizontalScrollBar().setValue(500)
    view.verticalScrollBar().setValue(700)

    view.setPixmap(make_pixmap())

    assert view.zoom() == 2.0
    assert view.image_label.width() == 2 * IMAGE_SIZE
    assert scroll(view) == QPoint(500, 700)


def test_small_image_stays_centred_when_zoomed(view):
    view.setPixmap(make_pixmap(100))
    view.set_zoom(0.5)
    label = view.image_label.geometry()
    centre = view.viewport().rect().center()
    assert label.width() == 50
    assert abs(label.center().x() - centre.x()) <= 1
    assert abs(label.center().y() - centre.y()) <= 1


# Existing input methods keep working on the new view.


def test_mouse_wheel_scrolls(view):
    pos = QPointF(150, 150)
    event = QWheelEvent(
        pos,
        QPointF(view.viewport().mapToGlobal(pos.toPoint())),
        QPoint(),
        QPoint(0, -120),
        Qt.NoButton,
        Qt.NoModifier,
        Qt.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(view.viewport(), event)
    assert view.verticalScrollBar().value() > 0
    assert view.zoom() == 1.0


def test_arrow_keys_scroll(view):
    view.setFocus()
    QTest.keyClick(view, Qt.Key_Down)
    QTest.keyClick(view, Qt.Key_Right)
    assert view.verticalScrollBar().value() > 0
    assert view.horizontalScrollBar().value() > 0


def test_scroll_bars_shown_for_large_image(view):
    assert view.horizontalScrollBar().maximum() > 0
    assert view.verticalScrollBar().maximum() > 0
    assert view.verticalScrollBar().isVisible()
