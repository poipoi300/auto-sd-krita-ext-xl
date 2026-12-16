import resource

import pytest
from PyQt5.QtCore import QEvent, QObject, QPoint, QPointF, QSize, Qt
from PyQt5.QtGui import QColor, QPixmap, QTouchEvent, QWheelEvent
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
    label_point = view.canvas.mapFrom(view.viewport(), viewport_point)
    return QPointF(label_point) / view.zoom()


def emulated_finger(view, viewport_point):
    """Where the view sees a QTest touch aimed at `viewport_point`.

    Qt 5's QTest reports touch screen positions in window coordinates, so
    they are off by the window's position on the virtual screen. Real
    touchscreens report true screen positions.
    """
    return viewport_point - view.window().mapToGlobal(QPoint(0, 0))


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


def test_dragging_back_from_an_edge_moves_at_once(view, touch_device):
    view.horizontalScrollBar().setValue(20)

    # Drag right 100 px: the image can only scroll 20 px before the edge.
    gesture(view, touch_device, [(100, 150)], [(200, 150)], [(190, 150)])

    # Coming back 10 px scrolls 10 px, not after a 80 px dead zone.
    assert view.horizontalScrollBar().value() == 10


def test_two_finger_drag_back_from_an_edge_moves_at_once(view):
    """Real two-finger drags wobble the spread a little on every frame."""
    view.horizontalScrollBar().setValue(20)

    def frame(x, half):
        view._track_touch(
            {
                0: QPointF(x - half, 150),
                1: QPointF(x + half, 150),
            }
        )

    for i, x in enumerate(range(100, 201, 10)):
        frame(x, 50 + 0.5 * (i % 2))
    frame(190, 50)  # same spread as the last frame: a pure pan back
    view._track_touch({})

    assert view.horizontalScrollBar().value() == 10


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
    centre = emulated_finger(view, QPoint(150, 150))
    before = image_point_at(view, centre)

    gesture(
        view,
        touch_device,
        [(100, 150), (200, 150)],
        [(75, 150), (225, 150)],
        [(50, 150), (250, 150)],
    )

    assert view.zoom() == pytest.approx(2.0)
    assert view.canvas.size().width() == 2 * IMAGE_SIZE
    after = image_point_at(view, centre)
    assert after.x() == pytest.approx(before.x(), abs=0.5)
    assert after.y() == pytest.approx(before.y(), abs=0.5)


def test_two_finger_drag_pans_without_zooming(view, touch_device):
    view.horizontalScrollBar().setValue(300)
    view.verticalScrollBar().setValue(300)

    # A slight shift on release must not trigger QAbstractScrollArea's own
    # PanGesture to scroll after TouchEnd.
    touch(view, touch_device).press(0, QPoint(100, 150)).press(
        1, QPoint(200, 150)
    ).commit()
    touch(view, touch_device).move(0, QPoint(60, 110)).move(
        1, QPoint(160, 110)
    ).commit()
    touch(view, touch_device).release(0, QPoint(60, 95)).release(
        1, QPoint(160, 95)
    ).commit()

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
    start = QPointF(150, 150)

    view._track_touch({0: start})
    for step in range(1, 11):
        view._track_touch({0: start - QPointF(0.4 * step, 0)})
    view._track_touch({})

    assert view.horizontalScrollBar().value() == 304


@pytest.mark.parametrize("start_scroll, anchor", [(0, 60), (50, 150), (100, 100)])
def test_slow_pinch_keeps_point_under_fingers(view, start_scroll, anchor):
    """A pinch reported over many small frames must not drift."""
    view.horizontalScrollBar().setValue(start_scroll)
    view.verticalScrollBar().setValue(start_scroll)
    centre = QPointF(anchor, anchor)
    before = image_point_at(view, centre.toPoint())

    frames = 240
    for i in range(frames + 1):
        half = 20 + 20 * i / frames  # spread doubles: zoom 1 -> 2
        view._track_touch(
            {
                0: centre - QPointF(half, 0),
                1: centre + QPointF(half, 0),
            }
        )
    view._track_touch({})

    assert view.zoom() == pytest.approx(2.0)
    after = image_point_at(view, centre.toPoint())
    assert after.x() == pytest.approx(before.x(), abs=0.5)
    assert after.y() == pytest.approx(before.y(), abs=0.5)


def test_pinch_on_small_centred_image_ends_under_fingers(view, touch_device):
    view.setPixmap(make_pixmap(100))
    QTest.qWait(20)  # let the scroll bars hide and the image re-centre
    assert view.canvas.pos() == QPoint(100, 100)
    finger = emulated_finger(view, QPoint(170, 160))
    before = image_point_at(view, finger)

    gesture(
        view,
        touch_device,
        [(160, 160), (180, 160)],
        [(130, 160), (210, 160)],
        [(70, 160), (270, 160)],
    )

    assert view.zoom() == pytest.approx(10.0)
    after = image_point_at(view, finger)
    assert after.x() == pytest.approx(before.x(), abs=0.1)
    assert after.y() == pytest.approx(before.y(), abs=0.1)


def test_swapping_fingers_in_one_event_does_not_jump(view, touch_device):
    view.horizontalScrollBar().setValue(300)
    view.verticalScrollBar().setValue(300)

    touch(view, touch_device).press(0, QPoint(100, 150)).press(
        1, QPoint(150, 150)
    ).commit()
    touch(view, touch_device).move(0, QPoint(100, 150)).release(
        1, QPoint(150, 150)
    ).press(2, QPoint(250, 250)).commit()
    assert scroll(view) == QPoint(300, 300)
    assert view.zoom() == 1.0

    touch(view, touch_device).release(0, QPoint(100, 150)).release(
        2, QPoint(250, 250)
    ).commit()


def test_touch_cancel_resets_the_gesture(view, touch_device):
    view.horizontalScrollBar().setValue(300)
    view.verticalScrollBar().setValue(300)

    touch(view, touch_device).press(0, QPoint(100, 100)).commit()
    cancel = QTouchEvent(QEvent.TouchCancel, touch_device, Qt.NoModifier)
    QApplication.sendEvent(view.viewport(), cancel)

    # Same finger id, new place: must start a new gesture, not jump.
    touch(view, touch_device).press(0, QPoint(250, 250)).commit()
    touch(view, touch_device).move(0, QPoint(240, 240)).commit()
    touch(view, touch_device).release(0, QPoint(240, 240)).commit()
    assert scroll(view) == QPoint(310, 310)


def test_empty_preview_ignores_pinch_and_clears(view, touch_device):
    view.setPixmap(QPixmap())
    assert view.canvas.size() == QSize(0, 0)
    assert view.horizontalScrollBar().maximum() == 0

    gesture(view, touch_device, [(100, 150), (200, 150)], [(50, 150), (250, 150)])
    assert view.zoom() == 1.0

    view.setPixmap(make_pixmap())
    assert view.canvas.size() == QSize(IMAGE_SIZE, IMAGE_SIZE)


def test_differently_sized_images_keep_zoom(view):
    """Previews show at the user's zoom, 100% unless they pinched."""
    for size in (512, 2048, 64):
        view.setPixmap(make_pixmap(size))
        assert view.zoom() == 1.0
        assert view.canvas.width() == size

    view.set_zoom(2.0)
    view.setPixmap(make_pixmap(300))
    assert view.canvas.width() == 600


def test_size_change_mid_gesture_reanchors_cleanly(view):
    """A differently sized preview arriving mid-gesture must not jump."""
    view.setPixmap(make_pixmap(100))
    view.set_zoom(2.0)
    QTest.qWait(20)
    view._track_touch({0: QPointF(200, 200)})
    view._track_touch({0: QPointF(100, 100)})

    # A larger image arrives while the finger is still down: re-anchor on the
    # next frame instead of jumping from the centred small-image anchor.
    view.setPixmap(make_pixmap(1000))
    QTest.qWait(20)
    scroll_after = scroll(view)
    view._track_touch({0: QPointF(99, 100)})
    assert scroll(view) == scroll_after
    view._track_touch({0: QPointF(89, 100)})
    assert scroll(view) == QPoint(scroll_after.x() + 10, scroll_after.y())
    view._track_touch({})


def test_set_zoom_mid_gesture_does_not_snap_back(view):
    """Calling set_zoom during an active pinch resets the pinch baseline."""
    view._track_touch({0: QPointF(110, 150), 1: QPointF(190, 150)})
    view._track_touch({0: QPointF(100, 150), 1: QPointF(200, 150)})
    assert view.zoom() == pytest.approx(1.25)

    view.set_zoom(3.0)
    assert view.zoom() == pytest.approx(3.0)

    # Next touch frame re-anchors at 3.0 instead of snapping back to 1.25.
    view._track_touch({0: QPointF(99, 150), 1: QPointF(201, 150)})
    assert view.zoom() == pytest.approx(3.0)
    view._track_touch({0: QPointF(48, 150), 1: QPointF(252, 150)})
    assert view.zoom() == pytest.approx(6.0)
    view._track_touch({})


def test_zoomed_repaint_does_not_scale_whole_image(qapp):
    """Painting a 4096 px preview at 10x costs about one viewport."""
    view = TouchImageView()
    view.resize(400, 400)
    view.setPixmap(make_pixmap(4096))
    view.show()
    assert QTest.qWaitForWindowExposed(view)
    try:
        view.viewport().repaint()
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        view.set_zoom(MAX_ZOOM)
        view.viewport().repaint()
        grown_mib = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
    finally:
        view.close()
        view.deleteLater()
    # A full scaled copy would be 40960^2 * 4 bytes, about 6.4 GiB.
    assert grown_mib < 100


def test_new_image_of_same_size_keeps_zoom_and_scroll(view):
    view.set_zoom(2.0)
    view.horizontalScrollBar().setValue(500)
    view.verticalScrollBar().setValue(700)

    view.setPixmap(make_pixmap())

    assert view.zoom() == 2.0
    assert view.canvas.width() == 2 * IMAGE_SIZE
    assert scroll(view) == QPoint(500, 700)


def test_small_image_stays_centred_when_zoomed(view):
    view.setPixmap(make_pixmap(100))
    view.set_zoom(0.5)
    label = view.canvas.geometry()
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
