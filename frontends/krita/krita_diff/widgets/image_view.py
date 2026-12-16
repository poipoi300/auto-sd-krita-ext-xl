from krita import QEvent, QLabel, QPoint, QPointF, QScrollArea, QSize, Qt

MIN_ZOOM = 0.1
MAX_ZOOM = 10.0

_TOUCH_EVENTS = (
    QEvent.TouchBegin,
    QEvent.TouchUpdate,
    QEvent.TouchEnd,
    QEvent.TouchCancel,
)


class TouchImageView(QScrollArea):
    """Scrollable image view that can be panned and pinch-zoomed by touch.

    Mouse wheel, arrow keys and scroll bars keep the usual QScrollArea
    behaviour. One finger drags the image, two fingers pan and pinch-zoom
    around the point between them, as on the Krita canvas.
    """

    def __init__(self, *args, **kwargs):
        super(TouchImageView, self).__init__(*args, **kwargs)

        self.image_label = QLabel()
        self.image_label.setScaledContents(True)
        self.setWidget(self.image_label)
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignCenter)
        self.viewport().setAttribute(Qt.WA_AcceptTouchEvents)
        # QAbstractScrollArea scrolls on its own two-finger pan gesture too,
        # which would move the image twice as far as the fingers.
        self.viewport().ungrabGesture(Qt.PanGesture)

        self._zoom = 1.0
        self._image_size = QSize()
        # Gesture baseline: finger count, centroid (global coords) and spread.
        self._touch_count = 0
        self._touch_centroid = QPointF()
        self._touch_spread = 0.0

    def zoom(self):
        return self._zoom

    def setPixmap(self, pixmap):
        """Show a new image, keeping the current zoom and scroll position."""
        self._image_size = pixmap.size()
        self.image_label.setPixmap(pixmap)
        self._resize_label()

    def set_zoom(self, zoom, anchor=None):
        """Zoom to `zoom`, keeping the image point under `anchor` in place.

        `anchor` is in viewport coordinates and defaults to its centre.
        """
        zoom = min(max(zoom, MIN_ZOOM), MAX_ZOOM)
        if zoom == self._zoom:
            return
        if anchor is None:
            anchor = QPointF(self.viewport().rect().center())
        label_pos = QPointF(self.image_label.pos())
        image_point = (anchor - label_pos) / self._zoom
        self._zoom = zoom
        self._resize_label()
        target = image_point * zoom - anchor
        self.horizontalScrollBar().setValue(round(target.x()))
        self.verticalScrollBar().setValue(round(target.y()))

    def _resize_label(self):
        if self._image_size.isEmpty():
            return
        self.image_label.resize(
            max(1, round(self._image_size.width() * self._zoom)),
            max(1, round(self._image_size.height() * self._zoom)),
        )

    def viewportEvent(self, event):
        if event.type() in _TOUCH_EVENTS:
            self._touch_event(event)
            event.accept()
            return True
        return super(TouchImageView, self).viewportEvent(event)

    def _touch_event(self, event):
        points = [
            p.screenPos()
            for p in event.touchPoints()
            if p.state() != Qt.TouchPointReleased
        ]
        if event.type() in (QEvent.TouchEnd, QEvent.TouchCancel):
            points = []
        self._track_touch(points)

    def _track_touch(self, points):
        """Pan and zoom for fingers now at `points` (global coordinates)."""
        if not points:
            self._touch_count = 0
            return

        centroid = sum(points, QPointF()) / len(points)
        spread = sum(_distance(p, centroid) for p in points) / len(points)

        if len(points) != self._touch_count:
            # A finger was added or lifted: restart from here so the image
            # does not jump towards the new centroid.
            self._touch_count = len(points)
            self._touch_centroid = centroid
            self._touch_spread = spread
            return

        # Scroll bars move in whole pixels: carry the sub-pixel remainder in
        # the baseline so slow drags still pan.
        delta = centroid - self._touch_centroid
        step = _to_point(delta)
        hbar = self.horizontalScrollBar()
        vbar = self.verticalScrollBar()
        hbar.setValue(hbar.value() - step.x())
        vbar.setValue(vbar.value() - step.y())
        self._touch_centroid = centroid - (delta - QPointF(step))

        if len(points) > 1 and self._touch_spread > 0 and spread > 0:
            anchor = QPointF(self.viewport().mapFromGlobal(_to_point(centroid)))
            self.set_zoom(self._zoom * spread / self._touch_spread, anchor)
        self._touch_spread = spread


def _distance(a, b):
    d = a - b
    return (d.x() ** 2 + d.y() ** 2) ** 0.5


def _to_point(p):
    return QPoint(round(p.x()), round(p.y()))
