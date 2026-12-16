from krita import (
    QEvent,
    QFrame,
    QPainter,
    QPixmap,
    QPoint,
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
        painter = QPainter(self)
        painter.setClipRect(event.rect())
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
        # QAbstractScrollArea scrolls on its own two-finger pan gesture too,
        # which would move the image twice as far as the fingers.
        self.viewport().ungrabGesture(Qt.PanGesture)

        # Gesture baseline, reset whenever the set of fingers changes: the
        # image point held under the fingers, their spread, and the zoom.
        self._touch_ids = frozenset()
        self._touch_anchor = QPointF()
        self._touch_spread = 0.0
        self._touch_zoom = 1.0

    def zoom(self):
        return self.canvas.zoom

    def setPixmap(self, pixmap):
        """Show a new image, keeping the zoomed area in view.

        When the image size changes, as between a first pass and a hires
        pass, the zoom is rescaled so the image keeps its size on screen.
        """
        old_size = self.canvas.pixmap.size()
        new_size = pixmap.size()
        if (
            not old_size.isEmpty()
            and not new_size.isEmpty()
            and new_size.width() != old_size.width()
        ):
            self.canvas.zoom = _clamp_zoom(
                self.canvas.zoom * old_size.width() / new_size.width()
            )
        self.canvas.pixmap = pixmap
        self._resize_canvas()
        self.canvas.update()

    def set_zoom(self, zoom, anchor=None):
        """Zoom to `zoom`, keeping the image point under `anchor` in place.

        `anchor` is in viewport coordinates and defaults to its centre.
        """
        if self.canvas.pixmap.isNull():
            return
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
        return super(TouchImageView, self).viewportEvent(event)

    def _touch_event(self, event):
        points = {}
        if event.type() not in (QEvent.TouchEnd, QEvent.TouchCancel):
            points = {
                p.id(): p.screenPos()
                for p in event.touchPoints()
                if p.state() != Qt.TouchPointReleased
            }
        self._track_touch(points)

    def _track_touch(self, points):
        """Pan and zoom for fingers at `points`, global positions by id."""
        if not points or self.canvas.pixmap.isNull():
            self._touch_ids = frozenset()
            return

        origin = QPointF(self.viewport().mapToGlobal(QPoint(0, 0)))
        local = [p - origin for p in points.values()]
        centroid = sum(local, QPointF()) / len(local)
        spread = sum(_distance(p, centroid) for p in local) / len(local)

        ids = frozenset(points)
        if ids != self._touch_ids:
            # Fingers were added, lifted or swapped: restart from here so
            # the image does not jump towards the new centroid.
            self._touch_ids = ids
            self._touch_anchor = self._image_point(centroid)
            self._touch_spread = spread
            self._touch_zoom = self.canvas.zoom
            return

        zoom_before = self.canvas.zoom
        if len(local) > 1 and self._touch_spread > 0 and spread > 0:
            wanted = self._touch_zoom * spread / self._touch_spread
            self._apply_zoom(wanted)
            if self.canvas.zoom != wanted:
                # At a zoom limit: pinching back zooms again straight away.
                self._touch_zoom = self.canvas.zoom
                self._touch_spread = spread

        stuck_x, stuck_y = self._scroll_to(self._touch_anchor, centroid)
        # When a drag pushes past a scroll edge, let the anchor slide with
        # the fingers so that dragging back moves the image at once. While
        # zooming, or while the image fits the viewport and is centred, keep
        # it, so the point under the fingers comes back under them once the
        # image can scroll there.
        if (stuck_x or stuck_y) and self.canvas.zoom == zoom_before:
            actual = self._image_point(centroid)
            if stuck_x:
                self._touch_anchor.setX(actual.x())
            if stuck_y:
                self._touch_anchor.setY(actual.y())


def _clamp_zoom(zoom):
    return min(max(zoom, MIN_ZOOM), MAX_ZOOM)


def _distance(a, b):
    d = a - b
    return (d.x() ** 2 + d.y() ** 2) ** 0.5
