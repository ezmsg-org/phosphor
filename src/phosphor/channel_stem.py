"""CPU-painted stem plot of one value per channel, with a histogram on the same value axis.

The companion of the per-channel grids: a grid shows *where* a value is, a stem
plot shows how large it is next to the others. Channels are categories, so each
gets its own stem from zero and nothing joins them. The histogram on the right
says how the values are spread. Painted with QPainter for
the reason :class:`~phosphor.channel_heatmap.ChannelHeatmapWidget` is: it can
sit beside a live GPU canvas without opening a second one.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .x_axis import _nice_125

logger = logging.getLogger(__name__)

__all__ = ["ChannelStemWidget"]

_BG_COLOR = QtGui.QColor(20, 20, 24)
_GRID_COLOR = QtGui.QColor(48, 48, 56)
_TEXT_COLOR = QtGui.QColor(200, 200, 210)
_REFERENCE_COLOR = QtGui.QColor(232, 232, 232)
_DEFAULT_COLOR = QtGui.QColor(120, 170, 230)
_BAR_COLOR = QtGui.QColor(125, 130, 145)
_MARGIN = 8
_TICK_GAP = 6
_MAX_HEAD_RADIUS = 4.0
_HISTOGRAM_FRACTION = 0.18  # of the width right of the value axis
_HISTOGRAM_GAP = 12
_BIN_PX = 6.0  # how tall a histogram bar is, about


class ChannelStemWidget(QtWidgets.QWidget):
    """One stem per channel from zero to its value, and how many channels have each value.

    Stems are evenly spaced and labelled by channel. Both plots share the value
    axis, which runs from zero to just above the largest value, and further for
    a reference line up to twice that value. Scrolling moves its upper end, so
    one outlier need not flatten the rest: what is above is cut off in both
    plots. Double-click to refit. Hovering reads out a channel or a bar. Values
    are magnitudes: a negative one is drawn, and counted, at zero.
    """

    def __init__(
        self,
        channel_labels: Sequence[str],
        *,
        value_unit: str = "",
        value_format: str = "{:.1f}",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._labels = list(channel_labels)
        self._unit = value_unit
        self._format = value_format
        self._values = np.full(len(self._labels), np.nan)
        self._colors: list[QtGui.QColor] | None = None
        self._annotations: list[str] | None = None
        self._reference_lines: list[float] = []
        self._zoomed_top: float | None = None
        # Where the stems and the histogram were last painted.
        self._plot = QtCore.QRectF()
        self._histogram_area = QtCore.QRectF()
        self.setMouseTracking(True)
        self.setMinimumHeight(80)

    # ---- Public API ----------------------------------------------------

    def push_data(self, values: np.ndarray) -> None:
        v = np.asarray(values, dtype=np.float64).reshape(-1)
        if self._fits("push_data", v.size):
            self._values = v
            self.update()

    def clear_values(self) -> None:
        """Drop every value and the zoom, e.g. before changing source."""
        self._values = np.full(len(self._labels), np.nan)
        self._zoomed_top = None
        self.update()

    def set_colors(self, rgba: np.ndarray | None) -> None:
        """Colour each channel; ``None`` goes back to one colour for all."""
        if rgba is None:
            self._colors = None
        else:
            rows = np.asarray(rgba, dtype=np.float64).reshape(-1, 4)
            if not self._fits("set_colors", len(rows)):
                return
            self._colors = [QtGui.QColor.fromRgbF(*row) for row in rows.tolist()]
        self.update()

    def set_annotations(self, annotations: Sequence[str] | None) -> None:
        """Per-channel words for the tooltip, after the value."""
        if annotations is None or self._fits("set_annotations", len(annotations)):
            self._annotations = None if annotations is None else list(annotations)

    def set_reference_lines(self, values: Sequence[float]) -> None:
        """Dashed horizontal lines, e.g. limits the values are judged against."""
        self._reference_lines = [float(v) for v in values]
        self.update()

    def _fits(self, what: str, n: int) -> bool:
        if n != len(self._labels):
            logger.warning("%s got %d entries for %d channels; ignoring.", what, n, len(self._labels))
        return n == len(self._labels)

    # ---- Geometry ------------------------------------------------------

    def _top(self) -> float:
        """The value at the top of the axis."""
        return self._fitted_top() if self._zoomed_top is None else self._zoomed_top

    def _fitted_top(self) -> float:
        finite = self._values[np.isfinite(self._values)]
        largest = float(finite.max(initial=0.0))
        if largest <= 0:
            return 1.0
        return 1.05 * max([largest, *(line for line in self._reference_lines if line <= 2 * largest)])

    def _x(self, index: int) -> float:
        return self._plot.left() + (index + 0.5) * self._plot.width() / len(self._labels)

    def _y(self, value: float, top: float) -> float:
        return self._plot.bottom() - max(value, 0.0) / top * self._plot.height()

    def _histogram(self, top: float) -> tuple[np.ndarray, np.ndarray]:
        """Channels per bin from zero to *top*, and the bins' edges."""
        finite = self._values[np.isfinite(self._values)]
        bins = max(4, round(self._histogram_area.height() / _BIN_PX))
        return np.histogram(np.maximum(finite, 0.0), bins=bins, range=(0.0, top))

    def _channel_at(self, x: float) -> int:
        """The channel whose slot holds widget coordinate *x*, or -1."""
        if not self._labels or not self._plot.left() <= x < self._plot.right():
            return -1
        return int((x - self._plot.left()) / self._plot.width() * len(self._labels))

    # ---- Painting ------------------------------------------------------

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), _BG_COLOR)
        if not self._labels:
            return
        metrics = painter.fontMetrics()
        text_h = metrics.height()
        top = self._top()
        step = _nice_125(top / max(1.0, min(5.0, self.height() / (3 * text_h))))
        decimals = max(0, -math.floor(math.log10(step)))
        ticks = [(i * step, f"{i * step:.{decimals}f}") for i in range(int(top / step) + 1)]

        # The unit stands above the value axis, the channel labels under the stems.
        left = _MARGIN + max(metrics.horizontalAdvance(text) for _, text in ticks) + _TICK_GAP
        width = max(1.0, self.width() - left - _MARGIN)
        histogram_w = _HISTOGRAM_FRACTION * width
        self._plot = QtCore.QRectF(
            left,
            _MARGIN + 1.5 * text_h,
            max(1.0, width - histogram_w - _HISTOGRAM_GAP),
            max(1.0, self.height() - 2 * _MARGIN - 2.5 * text_h - _TICK_GAP),
        )
        plot = self._plot
        self._histogram_area = QtCore.QRectF(
            self.width() - _MARGIN - histogram_w, plot.top(), histogram_w, plot.height()
        )
        right = self._histogram_area.right()
        painter.setPen(_TEXT_COLOR)
        painter.drawText(QtCore.QPointF(_MARGIN, _MARGIN + metrics.ascent()), self._unit)
        for value, text in ticks:
            y = self._y(value, top)
            painter.setPen(_GRID_COLOR)
            painter.drawLine(QtCore.QPointF(plot.left(), y), QtCore.QPointF(right, y))
            painter.setPen(_TEXT_COLOR)
            x = plot.left() - _TICK_GAP - metrics.horizontalAdvance(text)
            painter.drawText(QtCore.QPointF(x, y + metrics.ascent() / 2 - 1), text)
        self._paint_channel_labels(painter, metrics)
        self._paint_histogram(painter, metrics, top)

        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        radius = min(_MAX_HEAD_RADIUS, max(1.5, 0.45 * plot.width() / len(self._labels)))
        for i in np.flatnonzero(np.isfinite(self._values)).tolist():
            color = self._colors[i] if self._colors is not None else _DEFAULT_COLOR
            head = QtCore.QPointF(self._x(i), max(self._y(self._values[i], top), plot.top()))
            painter.setPen(QtGui.QPen(color, 1))
            painter.drawLine(QtCore.QPointF(head.x(), plot.bottom()), head)
            if self._values[i] > top:
                continue  # cut off: no head, so it does not read as its value
            painter.setBrush(color)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.drawEllipse(head, radius, radius)

        painter.setPen(QtGui.QPen(_REFERENCE_COLOR, 1, QtCore.Qt.PenStyle.DashLine))
        for line in self._reference_lines:
            if 0 <= line <= top:
                y = self._y(line, top)
                painter.drawLine(QtCore.QPointF(plot.left(), y), QtCore.QPointF(right, y))

    def _paint_histogram(self, painter: QtGui.QPainter, metrics: QtGui.QFontMetrics, top: float) -> None:
        """Bars growing right from the area's left edge, over a count axis from 0 to a round number."""
        area = self._histogram_area
        counts, edges = self._histogram(top)
        full = max(1, round(_nice_125(max(1, counts.max()))))
        for count, low, high in zip(counts.tolist(), edges[:-1], edges[1:], strict=True):
            if count:
                y = self._y(high, top)
                bar = QtCore.QRectF(area.left(), y, count / full * area.width(), max(1.0, self._y(low, top) - y - 1))
                painter.fillRect(bar, _BAR_COLOR)
        painter.setPen(_GRID_COLOR)
        painter.drawLine(area.topLeft(), area.bottomLeft())
        painter.setPen(_TEXT_COLOR)
        y = area.bottom() + _TICK_GAP + metrics.ascent()
        painter.drawText(QtCore.QPointF(area.left(), y), "0")
        text = f"{full} ch"
        painter.drawText(QtCore.QPointF(area.right() - metrics.horizontalAdvance(text), y), text)

    def _paint_channel_labels(self, painter: QtGui.QPainter, metrics: QtGui.QFontMetrics) -> None:
        """As many channel labels as fit side by side, always from the first channel."""
        widest = max(metrics.horizontalAdvance(label) for label in self._labels)
        every = math.ceil((widest + 2 * _TICK_GAP) * len(self._labels) / self._plot.width())
        y = self._plot.bottom() + _TICK_GAP + metrics.ascent()
        for i in range(0, len(self._labels), every):
            width = metrics.horizontalAdvance(self._labels[i])
            x = max(min(self._x(i) - width / 2, self._plot.right() - width), 0.0)
            painter.drawText(QtCore.QPointF(x, y), self._labels[i])

    # ---- Zoom ----------------------------------------------------------

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Up brings the axis's upper end down; down raises it again, as far as the fitted one."""
        steps = event.angleDelta().y() / 120.0
        fitted = self._fitted_top()
        top = self._top() * 0.85**steps
        self._zoomed_top = None if top >= fitted else max(top, 1e-3 * fitted)
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, _event: QtGui.QMouseEvent) -> None:
        self._zoomed_top = None
        self.update()

    # ---- Hover tooltip -------------------------------------------------

    def _bar_text(self, y: float) -> str:
        """What the histogram bar at widget coordinate *y* counts."""
        area = self._histogram_area
        counts, edges = self._histogram(self._top())
        i = min(int((area.bottom() - y) / area.height() * len(counts)), len(counts) - 1)
        unit = f" {self._unit}" if self._unit else ""
        channels = "channel" if counts[i] == 1 else "channels"
        return f"{counts[i]} {channels}, {self._format.format(edges[i])} to {self._format.format(edges[i + 1])}{unit}"

    def _tooltip_text(self, index: int) -> str:
        value = self._values[index]
        if not np.isfinite(value):
            return f"{self._labels[index]}: n/a"
        unit = f" {self._unit}" if self._unit else ""
        note = self._annotations[index] if self._annotations else ""
        return f"{self._labels[index]}: {self._format.format(value)}{unit}" + (f" ({note})" if note else "")

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        index = self._channel_at(event.position().x())
        if index >= 0:
            text = self._tooltip_text(index)
        elif self._histogram_area.contains(event.position()):
            text = self._bar_text(event.position().y())
        else:
            text = ""  # hides it
        QtWidgets.QToolTip.showText(event.globalPosition().toPoint(), text, self)
