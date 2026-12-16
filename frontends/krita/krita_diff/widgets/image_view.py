from krita import (
    QEvent,
    QFrame,
    QPainter,
    QPixmap,
    QPointF,
    QScrollArea,
    Qt,
    QWidget,
)

MIN_ZOOM = 0.1
MAX_ZOOM = 10.0

_TOUCH_EVENTS = (
    QEvent.TouchBegin,
    QEvent.TouchUpdate,
    QEvent.TouchEnd,
    QEvent.TouchCancel,
)


class ZoomedPixmap(QWidget):
    """Paints a pixmap scaled by `zoom`.

    Only the exposed part is drawn, so zooming into a large preview never
    builds a scaled copy of the whole image the way QLabel's scaled contents
    does.
    """

    def __init__(self, *args, **kwargs):
        super(ZoomedPixmap, self).__init__(*args, **kwargs)
        self.pixmap = QPixmap()
        self.zoom = 1.0

    def paintEvent(self, event):
        if self.pixmap.isNull():
            return
        # Qt clips a paintEvent painter to the exposed region.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.scale(self.zoom, self.zoom)
        painter.drawPixmap(0, 0, self.pixmap)


class TouchImageView(QScrollArea):
    """Scrollable image view that can be panned and pinch-zoomed by touch.

    Mouse wheel, arrow keys and scroll bars keep the usual QScrollArea
    behaviour. One finger drags the image, two fingers pan and pinch-zoom,
    keeping the image point between them under the fingers as on the Krita
    canvas.
    """

    def __init__(self, *args, **kwargs):
        super(TouchImageView, self).__init__(*args, **kwargs)

        self.canvas = ZoomedPixmap()
        self.setWidget(self.canvas)
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignCenter)
        self.setFrameShape(QFrame.NoFrame)
        self.viewport().setAttribute(Qt.WA_AcceptTouchEvents)
        # QAbstractScrollArea grabs Qt.PanGesture on its viewport. Keep the
        # grab and consume gesture events in viewportEvent so neither this
        # view nor the outer docker QScrollArea double-scrolls or hijacks
        # two-finger touches.
        self.viewport().grabGesture(Qt.PanGesture)

        # Gesture baseline, reset whenever the set of fingers changes: the
        # image point held under the fingers, their spread, and the zoom.
        self._touch_ids = frozenset()
        self._touch_anchor = QPointF()
        self._touch_centroid = QPointF()
        self._touch_spread = 0.0
        self._touch_zoom = 1.0

    def zoom(self):
        return self.canvas.zoom

    def setPixmap(self, pixmap):
        """Show a new image, keeping the current zoom and scroll position."""
        if pixmap.size() != self.canvas.pixmap.size():
            self._touch_ids = frozenset()
        self.canvas.pixmap = pixmap
        self._resize_canvas()
        self.canvas.update()

    def set_zoom(self, zoom, anchor=None):
        """Zoom to `zoom`, keeping the image point under `anchor` in place.

        `anchor` is in viewport coordinates and defaults to its centre.
        """
        if self.canvas.pixmap.isNull():
            return
        self._touch_ids = frozenset()
        if anchor is None:
            anchor = QPointF(self.viewport().rect().center())
        point = self._image_point(anchor)
        self._apply_zoom(zoom)
        self._scroll_to(point, anchor)

    def _apply_zoom(self, zoom):
        zoom = _clamp_zoom(zoom)
        if zoom != self.canvas.zoom:
            self.canvas.zoom = zoom
            self._resize_canvas()
            self.canvas.update()

    def _resize_canvas(self):
        size = self.canvas.pixmap.size()
        if size.isEmpty():
            self.canvas.resize(0, 0)
            return
        self.canvas.resize(
            max(1, round(size.width() * self.canvas.zoom)),
            max(1, round(size.height() * self.canvas.zoom)),
        )

    def _image_point(self, viewport_point):
        """Unzoomed image coordinates of a viewport point."""
        return (viewport_point - QPointF(self.canvas.pos())) / self.canvas.zoom

    def _scroll_to(self, image_point, viewport_point):
        """Scroll so `image_point` sits under `viewport_point`.

        Returns the axes, as (horizontal, vertical) booleans, where the image
        overflows the viewport but could not scroll far enough.
        """
        target = image_point * self.canvas.zoom - viewport_point
        stuck = []
        for bar, value in (
            (self.horizontalScrollBar(), target.x()),
            (self.verticalScrollBar(), target.y()),
        ):
            bar.setValue(round(value))
            stuck.append(bar.maximum() > 0 and abs(bar.value() - value) > 0.5)
        return stuck

    def viewportEvent(self, event):
        if event.type() in _TOUCH_EVENTS:
            self._touch_event(event)
            event.accept()
            return True
        if event.type() in (QEvent.Gesture, QEvent.GestureOverride):
            event.accept()
            return True
        return super(TouchImageView, self).viewportEvent(event)

    def _touch_event(self, event):
        points = {}
        if event.type() not in (QEvent.TouchEnd, QEvent.TouchCancel):
            points = {
                p.id(): p.pos()
                for p in event.touchPoints()
                if p.state() != Qt.TouchPointReleased
            }
        self._track_touch(points)

    def _track_touch(self, points):
        """Pan and zoom for fingers at `points`, viewport positions by id."""
        if not points or self.canvas.pixmap.isNull():
            self._touch_ids = frozenset()
            return

        local = list(points.values())
        centroid = sum(local, QPointF()) / len(local)
        spread = sum(_distance(p, centroid) for p in local) / len(local)

        ids = frozenset(points)
        if ids != self._touch_ids:
            # Fingers were added, lifted or swapped: restart from here so
            # the image does not jump towards the new centroid.
            self._touch_ids = ids
            self._touch_anchor = self._image_point(centroid)
            self._touch_centroid = centroid
            self._touch_spread = spread
            self._touch_zoom = self.canvas.zoom
            return

        if len(local) > 1 and self._touch_spread > 0 and spread > 0:
            wanted = self._touch_zoom * spread / self._touch_spread
            self._apply_zoom(wanted)
            if self.canvas.zoom != wanted:
                # At a zoom limit: pinching back zooms again straight away.
                self._touch_zoom = self.canvas.zoom
                self._touch_spread = spread

        stuck_x, stuck_y = self._scroll_to(self._touch_anchor, centroid)
        # When the fingers push past a scroll edge, let the anchor slide with
        # them so that dragging back moves the image at once. A pinch that
        # holds its centre keeps the anchor, so the point under the fingers
        # comes back under them once the growing image can scroll there.
        moved = centroid - self._touch_centroid
        self._touch_centroid = centroid
        actual = self._image_point(centroid)
        if stuck_x and moved.x():
            self._touch_anchor.setX(actual.x())
        if stuck_y and moved.y():
            self._touch_anchor.setY(actual.y())


def _clamp_zoom(zoom):
    return min(max(zoom, MIN_ZOOM), MAX_ZOOM)


def _distance(a, b):
    d = a - b
    return (d.x() ** 2 + d.y() ** 2) ** 0.5
