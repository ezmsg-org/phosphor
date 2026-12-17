"""CPU-painted single-channel sweeping time-frequency spectrogram widget.

Uses ``QImage`` + ``QPainter`` (like :class:`~phosphor.channel_heatmap.ChannelHeatmapWidget`),
which keeps per-column updates under 1 ms, renders crisp linear or logarithmic
frequency ticks and a labelled colour bar, and avoids multi-wgpu-canvas issues.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cmap as cmap_lib
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .constants import BG_COLOR, CURSOR_COLOR
from .spectrogram_buffer import SpectrogramBuffer
from .x_axis import XAxisWidget, _nice_125

__all__ = ["SpectrogramConfig", "SpectrogramWidget"]

_BORDER_COLOR = QtGui.QColor(48, 48, 56)
_AXIS_TEXT_COLOR = QtGui.QColor(180, 180, 180)
_LEGEND_TEXT_COLOR = QtGui.QColor(200, 200, 210)
_NAN_RGBA = (int(BG_COLOR[0] * 255), int(BG_COLOR[1] * 255), int(BG_COLOR[2] * 255), 255)
_Y_AXIS_WIDTH = 56
_TOP_MARGIN = 6
_BOTTOM_MARGIN = 2
_LEGEND_GAP = 8
_LEGEND_BAR_WIDTH = 12
_LEGEND_TEXT_GAP = 4
_LEGEND_STOPS = 32
_MAX_IMAGE_ROWS = 512


@dataclass
class SpectrogramConfig:
    n_channels: int
    srate: float
    n_bins: int
    step_rate: float
    freq_min: float = 0.0
    freq_step: float | None = None
    display_dur: float = 10.0
    max_columns: int = 1024
    channel_index: int = 0
    channel_labels: list[str] | None = None
    display_freq_max: float | None = None
    log_freq: bool = False
    cmap: str = "viridis"
    autoscale: bool = True
    vmin: float | None = None
    vmax: float | None = None
    value_unit: str = ""


class _SpectrogramCanvas(QtWidgets.QWidget):
    """Paints the Y-axis, sweeping spectrogram QImage, cursor line, and colour bar."""

    def __init__(self, owner: SpectrogramWidget) -> None:
        super().__init__(owner)
        self._owner = owner
        self.setMouseTracking(True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        self._owner._paint_canvas(self)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        self._owner._handle_hover(self, event)

    def leaveEvent(self, _event: QtCore.QEvent) -> None:
        QtWidgets.QToolTip.hideText()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        self._owner._handle_wheel(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        self._owner.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
        super().mousePressEvent(event)


class SpectrogramWidget(QtWidgets.QWidget):
    """Single-channel sweeping spectrogram compatible with :class:`ChannelPlotControlsWidget`."""

    def __init__(self, config: SpectrogramConfig, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._channel_labels = list(config.channel_labels) if config.channel_labels is not None else None
        self._value_unit = config.value_unit or ""
        self._full_n_bins = max(1, int(config.n_bins))
        self._set_freq_grid(config.srate, self._full_n_bins, config.freq_min, config.freq_step)

        if config.display_freq_max is not None and config.display_freq_max > 0:
            self._display_freq_max = max(self._min_zoom_freq(), min(float(config.display_freq_max), self._nyquist))
        else:
            self._display_freq_max = self._nyquist
        self._log_y = bool(config.log_freq)

        self._cmap = cmap_lib.Colormap(config.cmap)
        self._lut = self._build_lut(self._cmap)

        self.spectrogram_buffer = SpectrogramBuffer(
            n_channels=config.n_channels,
            n_bins=self._full_n_bins,
            step_rate=config.step_rate,
            display_dur=config.display_dur,
            max_columns=config.max_columns,
            channel_index=config.channel_index,
            autoscale=config.autoscale,
            vmin=config.vmin,
            vmax=config.vmax,
        )
        self._buffer = self.spectrogram_buffer

        # Layout: canvas above, XAxisWidget below (aligned with the plot rect).
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._canvas = _SpectrogramCanvas(self)
        layout.addWidget(self._canvas, stretch=1)

        self._x_axis_container = QtWidgets.QWidget(self)
        self._x_axis_layout = QtWidgets.QHBoxLayout(self._x_axis_container)
        self._x_axis_layout.setContentsMargins(_Y_AXIS_WIDTH, 0, 0, 0)
        self._x_axis_layout.setSpacing(0)
        self._time_axis = XAxisWidget(self.spectrogram_buffer.display_dur, unit="s", parent=self._x_axis_container)
        self._x_axis_layout.addWidget(self._time_axis)
        self._x_axis_container.setStyleSheet(
            f"background-color: rgb({int(BG_COLOR[0] * 255)},{int(BG_COLOR[1] * 255)},{int(BG_COLOR[2] * 255)});"
        )
        layout.addWidget(self._x_axis_container)

        # Floating channel overlay chip (matches ChannelPlotWidget._range_label)
        self._range_label = QtWidgets.QLabel(self._canvas)
        self._range_label.setStyleSheet(
            "background: rgba(25,25,30,200); color: #b4b4b4;"
            " padding: 2px 6px; font-size: 9pt;"
            " font-family: 'Menlo', 'Consolas', 'DejaVu Sans Mono', monospace;"
        )
        self._range_label.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._labels_visible = True
        self._range_label.show()

        # Backing RGBA image buffer (n_rows, n_columns, 4), uint8.
        self._img_rows = _MAX_IMAGE_ROWS
        self._rgba: np.ndarray | None = None
        self._qimage: QtGui.QImage | None = None
        self._row_map_key: tuple | None = None
        self._row_lo: np.ndarray | None = None
        self._row_hi: np.ndarray | None = None
        self._row_frac: np.ndarray | None = None
        self._row_bin_starts: np.ndarray | None = None
        self._row_bin_ends: np.ndarray | None = None
        self._row_freqs: np.ndarray | None = None
        self._last_history: np.ndarray | None = None
        self._last_write_col: int = 0
        self._last_vmin: float = self.spectrogram_buffer.vmin
        self._last_vmax: float = self.spectrogram_buffer.vmax
        self._plot_rect = QtCore.QRectF()

        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self._update_range_label()

    # ------------------------------------------------------------------
    # Frequency grid & LUT helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_lut(cm: cmap_lib.Colormap) -> np.ndarray:
        vals = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        rgba = np.clip(np.asarray(cm(vals)) * 255.0, 0, 255).astype(np.uint8)
        rgba[:, 3] = 255
        return rgba

    def _set_freq_grid(self, srate: float, n_bins: int, freq_min: float, freq_step: float | None) -> None:
        self._freq_origin = float(freq_min)
        if freq_step is not None and freq_step > 0:
            self._freq_step = float(freq_step)
            self._nyquist = self._freq_origin + self._freq_step * max(n_bins - 1, 1)
        else:
            self._nyquist = max(float(srate) / 2.0, 1e-6)
            self._freq_step = self._nyquist / max(n_bins - 1, 1) if n_bins > 1 else self._nyquist
        self._log_freq_min = max(self._freq_origin if self._freq_origin > 0 else self._freq_step, 1e-3)

    def _min_zoom_freq(self) -> float:
        return min(self._nyquist, max(self._log_freq_min * 4.0, self._freq_step * 4.0))

    def _ensure_row_map(self, n_rows: int) -> None:
        key = (n_rows, self._log_y, self._display_freq_max, self._full_n_bins, self._freq_origin, self._freq_step)
        if key == self._row_map_key:
            return
        self._row_map_key = key

        f_max = max(self._display_freq_max, self._log_freq_min * 1.01)
        if self._log_y:
            f_min = self._log_freq_min
            # Row 0 is top (f_max); row n_rows-1 is bottom (f_min).
            freqs = np.geomspace(f_max, f_min, n_rows)
            edges = np.geomspace(f_max, f_min, n_rows + 1)
        else:
            f_min = self._freq_origin
            freqs = np.linspace(f_max, f_min, n_rows)
            edges = np.linspace(f_max, f_min, n_rows + 1)

        step = max(self._freq_step, 1e-12)
        idx = np.clip((freqs - self._freq_origin) / step, 0.0, self._full_n_bins - 1.0)
        self._row_lo = np.floor(idx).astype(np.intp)
        self._row_hi = np.minimum(self._row_lo + 1, self._full_n_bins - 1)
        self._row_frac = (idx - self._row_lo).astype(np.float32)
        self._row_freqs = freqs

        # Bin range per row (for peak-preserving reduction when multiple source bins fall in one row).
        # Note: edges descend from f_max to f_min, so edge[r+1] is the lower freq and edge[r] is the upper freq.
        lo_edges = np.clip(np.floor((edges[1:] - self._freq_origin) / step).astype(np.intp), 0, self._full_n_bins - 1)
        hi_edges = np.clip(np.ceil((edges[:-1] - self._freq_origin) / step).astype(np.intp), 0, self._full_n_bins)
        self._row_bin_starts = lo_edges
        self._row_bin_ends = np.maximum(hi_edges, lo_edges + 1)

    def _resample_columns(self, cols_data: np.ndarray) -> np.ndarray:
        """Map ``(k, n_bins)`` linear-frequency spectra to ``(n_rows, k)`` display rows."""
        self._ensure_row_map(self._img_rows)
        # Base linear interpolation (smooth where bins are coarser than pixels, e.g. low freq in log mode).
        lo = cols_data[:, self._row_lo]  # (k, n_rows)
        hi = cols_data[:, self._row_hi]
        frac = self._row_frac[np.newaxis, :]
        vals = (lo * (1.0 - frac) + hi * frac).T  # (n_rows, k)

        # Peak-preserving max where multiple source bins compress into a single display row.
        spans = self._row_bin_ends - self._row_bin_starts
        compressed = np.flatnonzero(spans > 1)
        if compressed.size > 0:
            for r in compressed:
                sl = cols_data[:, self._row_bin_starts[r] : self._row_bin_ends[r]]
                # Guard all-NaN rows without RuntimeWarning
                valid = np.any(np.isfinite(sl), axis=1)
                if np.any(valid):
                    vals[r, valid] = np.nanmax(sl[valid], axis=1)
        return vals

    def _colorize(self, vals: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
        """Map ``(n_rows, k)`` floats to ``(n_rows, k, 4)`` uint8 RGBA."""
        span = max(vmax - vmin, 1e-12)
        finite = np.isfinite(vals)
        norm = np.clip((np.where(finite, vals, vmin) - vmin) / span, 0.0, 1.0)
        idx = np.clip((norm * 255.0).astype(np.uint8), 0, 255)
        rgba = self._lut[idx]
        if not np.all(finite):
            rgba[~finite] = _NAN_RGBA
        return rgba

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def log_freq(self) -> bool:
        return self._log_y

    def set_log_freq(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled != self._log_y:
            self._log_y = enabled
            self._row_map_key = None
            self.spectrogram_buffer._full_dirty = True
            self._canvas.update()

    @property
    def display_freq_max(self) -> float:
        return self._display_freq_max

    def set_display_freq_max(self, freq_max: float) -> None:
        clamped = max(self._min_zoom_freq(), min(float(freq_max), self._nyquist))
        if clamped != self._display_freq_max:
            self._display_freq_max = clamped
            self._row_map_key = None
            self.spectrogram_buffer._full_dirty = True
            self._canvas.update()

    @property
    def channel_labels_visible(self) -> bool:
        return self._labels_visible

    def set_channel_labels_visible(self, visible: bool) -> None:
        self._labels_visible = bool(visible)
        self._range_label.setVisible(self._labels_visible)

    def set_channel_labels(self, labels: list[str] | None) -> None:
        self._channel_labels = list(labels) if labels is not None else None
        self._update_range_label()

    def set_value_unit(self, unit: str | None) -> None:
        self._value_unit = unit or ""
        self._canvas.update()

    def push_data(self, spectra: np.ndarray, timestamps=None) -> None:
        """Push one spectrum ``(n_bins, n_channels)`` or a batch ``(n_frames, n_bins, n_channels)``."""
        self.spectrogram_buffer.push_data(spectra)
        self._canvas.update()

    def update_config(self, config: SpectrogramConfig) -> None:
        self._config = config
        self._channel_labels = list(config.channel_labels) if config.channel_labels is not None else None
        self._value_unit = config.value_unit or ""
        self._full_n_bins = max(1, int(config.n_bins))
        self._set_freq_grid(config.srate, self._full_n_bins, config.freq_min, config.freq_step)
        self._display_freq_max = max(self._min_zoom_freq(), min(self._display_freq_max, self._nyquist))
        self.spectrogram_buffer.set_n_channels(config.n_channels)
        if config.display_dur != self.spectrogram_buffer.display_dur:
            self.spectrogram_buffer.set_display_dur(config.display_dur)
            self._time_axis.set_range(self.spectrogram_buffer.display_dur)
        self._row_map_key = None
        self._update_range_label()
        self._canvas.update()

    # ------------------------------------------------------------------
    # Controls hooks (used by ChannelPlotControlsWidget & shortcuts)
    # ------------------------------------------------------------------

    def _time_zoom(self, factor: float) -> None:
        buf = self.spectrogram_buffer
        buf.set_display_dur(buf.display_dur * factor)
        self._time_axis.set_range(buf.display_dur)
        self._canvas.update()

    def _freq_zoom(self, factor: float) -> None:
        self.set_display_freq_max(self._display_freq_max * factor)

    def _zoom_amplitude(self, factor: float) -> None:
        self.spectrogram_buffer.scale_color_range(factor)
        self._canvas.update()

    def _channel_name(self, idx: int) -> str:
        if self._channel_labels and 0 <= idx < len(self._channel_labels):
            return self._channel_labels[idx]
        return f"Ch {idx}"

    def _update_range_label(self) -> None:
        buf = self.spectrogram_buffer
        idx = buf.channel_offset
        label = self._channel_name(idx)
        self._range_label.setText(f"Ch {idx + 1} / {buf.n_channels} \u2014 {label}")
        self._range_label.adjustSize()
        self._position_range_label()
        self._canvas.update()

    def _position_range_label(self) -> None:
        margin = 4
        x = _Y_AXIS_WIDTH + margin
        y = self._canvas.height() - self._range_label.height() - margin
        self._range_label.move(x, max(0, y))

    # ------------------------------------------------------------------
    # Keyboard & mouse events (mirrors ChannelPlotWidget / SweepWidget)
    # ------------------------------------------------------------------

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        key = event.key()
        buf = self.spectrogram_buffer
        handled = True
        if key == QtCore.Qt.Key.Key_Up:
            buf.set_channel_offset(buf.channel_offset - 1)
            self._update_range_label()
        elif key == QtCore.Qt.Key.Key_Down:
            buf.set_channel_offset(buf.channel_offset + 1)
            self._update_range_label()
        elif key == QtCore.Qt.Key.Key_PageUp:
            buf.set_channel_offset(buf.channel_offset - buf.page_step)
            self._update_range_label()
        elif key == QtCore.Qt.Key.Key_PageDown:
            buf.set_channel_offset(buf.channel_offset + buf.page_step)
            self._update_range_label()
        elif key == QtCore.Qt.Key.Key_Comma:
            self._time_zoom(0.5)
        elif key == QtCore.Qt.Key.Key_Period:
            self._time_zoom(2.0)
        elif key == QtCore.Qt.Key.Key_Minus:
            self._zoom_amplitude(0.8)
        elif key == QtCore.Qt.Key.Key_Equal:
            self._zoom_amplitude(1.25)
        elif key == QtCore.Qt.Key.Key_L:
            self.set_log_freq(not self._log_y)
        elif key == QtCore.Qt.Key.Key_A:
            buf.set_autoscale(not buf.autoscale)
            self._canvas.update()
        else:
            handled = False
        if handled:
            event.accept()
        else:
            super().keyPressEvent(event)

    def _handle_wheel(self, event: QtGui.QWheelEvent) -> None:
        mods = event.modifiers()
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.angleDelta().x()
        if delta == 0:
            return
        if mods & QtCore.Qt.KeyboardModifier.ControlModifier:
            self._time_zoom(0.5 if delta > 0 else 2.0)
        elif mods & QtCore.Qt.KeyboardModifier.ShiftModifier:
            self._zoom_amplitude(1.1 if delta > 0 else 0.9)
        else:
            step = -1 if delta > 0 else 1
            self.spectrogram_buffer.set_channel_offset(self.spectrogram_buffer.channel_offset + step)
            self._update_range_label()
        event.accept()

    def _handle_hover(self, canvas: _SpectrogramCanvas, event: QtGui.QMouseEvent) -> None:
        rect = self._plot_rect
        pos = event.position()
        if not rect.contains(pos) or self._last_history is None or self._row_freqs is None:
            QtWidgets.QToolTip.hideText()
            return
        buf = self.spectrogram_buffer
        fx = (pos.x() - rect.left()) / max(rect.width(), 1.0)
        fy = (pos.y() - rect.top()) / max(rect.height(), 1.0)
        col = max(0, min(int(fx * buf.n_columns), buf.n_columns - 1))
        row = max(0, min(int(fy * len(self._row_freqs)), len(self._row_freqs) - 1))
        freq = float(self._row_freqs[row])
        raw_bin = int(round((freq - self._freq_origin) / max(self._freq_step, 1e-12)))
        bin_idx = max(0, min(raw_bin, self._full_n_bins - 1))
        val = float(self._last_history[col, bin_idx])
        ch_name = self._channel_name(buf.channel_offset)
        unit = f" {self._value_unit}" if self._value_unit else ""
        val_str = f"{val:.3g}{unit}" if math.isfinite(val) else "n/a"
        tip = f"{ch_name} | {freq:.1f} Hz | {val_str}"
        QtWidgets.QToolTip.showText(event.globalPosition().toPoint(), tip, canvas)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _sync_image(self) -> None:
        full, dirty_cols, history, write_col, vmin, vmax = self.spectrogram_buffer.consume_dirty()
        self._last_history = history
        self._last_write_col = write_col
        self._last_vmin = vmin
        self._last_vmax = vmax

        n_cols = history.shape[0]
        if self._rgba is None or self._rgba.shape != (self._img_rows, n_cols, 4):
            self._rgba = np.empty((self._img_rows, n_cols, 4), dtype=np.uint8)
            self._rgba[:] = _NAN_RGBA
            full = True

        if full:
            resampled = self._resample_columns(history)
            self._rgba[:] = self._colorize(resampled, vmin, vmax)
        elif dirty_cols:
            idx = np.asarray(dirty_cols, dtype=np.intp)
            resampled = self._resample_columns(history[idx])
            self._rgba[:, idx, :] = self._colorize(resampled, vmin, vmax)

        h, w, _ = self._rgba.shape
        self._qimage = QtGui.QImage(self._rgba.data, w, h, w * 4, QtGui.QImage.Format.Format_RGBA8888)

    def _legend_labels(self) -> tuple[str, str]:
        unit = f" {self._value_unit}" if self._value_unit else ""
        return f"{self._last_vmax:.3g}{unit}", f"{self._last_vmin:.3g}{unit}"

    def _legend_width(self, metrics: QtGui.QFontMetrics) -> int:
        top_lbl, bot_lbl = self._legend_labels()
        text_w = max(metrics.horizontalAdvance(top_lbl), metrics.horizontalAdvance(bot_lbl), 32)
        return _LEGEND_GAP + _LEGEND_BAR_WIDTH + _LEGEND_TEXT_GAP + text_w + 6

    def _paint_canvas(self, canvas: _SpectrogramCanvas) -> None:
        self._sync_image()

        painter = QtGui.QPainter(canvas)
        bg = QtGui.QColor(int(BG_COLOR[0] * 255), int(BG_COLOR[1] * 255), int(BG_COLOR[2] * 255))
        painter.fillRect(canvas.rect(), bg)

        font = QtGui.QFont()
        font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
        font.setPointSize(9)
        painter.setFont(font)
        fm = painter.fontMetrics()

        legend_w = self._legend_width(fm)
        plot_x = _Y_AXIS_WIDTH
        plot_y = _TOP_MARGIN
        plot_w = max(10, canvas.width() - plot_x - legend_w)
        plot_h = max(10, canvas.height() - plot_y - _BOTTOM_MARGIN)
        self._plot_rect = QtCore.QRectF(plot_x, plot_y, plot_w, plot_h)

        # Keep XAxisWidget margins aligned with the spectrogram image horizontal extent.
        margins = self._x_axis_layout.contentsMargins()
        if margins.left() != plot_x or margins.right() != legend_w:
            self._x_axis_layout.setContentsMargins(plot_x, 0, legend_w, 0)

        # Draw spectrogram image
        if self._qimage is not None:
            painter.drawImage(self._plot_rect, self._qimage)

        # Draw sweeping cursor line
        n_cols = self.spectrogram_buffer.n_columns
        cursor_x = plot_x + (self._last_write_col / max(n_cols, 1)) * plot_w
        cc = CURSOR_COLOR
        cursor_qcolor = QtGui.QColor.fromRgbF(cc[0], cc[1], cc[2], cc[3] if len(cc) > 3 else 1.0)
        painter.setPen(QtGui.QPen(cursor_qcolor, 2.0))
        painter.drawLine(QtCore.QPointF(cursor_x, plot_y), QtCore.QPointF(cursor_x, plot_y + plot_h))

        # Plot border
        painter.setPen(QtGui.QPen(_BORDER_COLOR, 1))
        painter.drawRect(self._plot_rect)

        # Left Y-axis (frequency in Hz, linear or log)
        self._paint_y_axis(painter, fm, plot_x, plot_y, plot_h)

        # Right colour bar
        self._paint_legend(painter, fm, plot_x + plot_w, plot_y, plot_h, legend_w)

        painter.end()
        self._position_range_label()

    def _paint_y_axis(
        self,
        painter: QtGui.QPainter,
        fm: QtGui.QFontMetrics,
        plot_x: int,
        plot_y: int,
        plot_h: int,
    ) -> None:
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing)
        painter.setPen(_AXIS_TEXT_COLOR)
        f_max = max(self._display_freq_max, self._log_freq_min * 1.01)

        ticks: list[tuple[float, float]] = []  # (freq_hz, y_screen)
        if self._log_y:
            f_min = self._log_freq_min
            log_span = math.log10(f_max / f_min)
            exp_lo = math.floor(math.log10(f_min))
            exp_hi = math.ceil(math.log10(f_max))
            for e in range(int(exp_lo), int(exp_hi) + 1):
                base = 10.0**e
                for m in (1.0, 2.0, 5.0):
                    v = m * base
                    if f_min * 0.999 <= v <= f_max * 1.001:
                        frac = math.log10(v / f_min) / log_span
                        y = plot_y + (1.0 - frac) * plot_h
                        ticks.append((v, y))
        else:
            f_min = self._freq_origin
            span = max(f_max - f_min, 1e-9)
            step = _nice_125(span / max(2, plot_h // 55))
            v = math.ceil(f_min / step) * step
            while v <= f_max + step * 0.01:
                frac = (v - f_min) / span
                y = plot_y + (1.0 - frac) * plot_h
                ticks.append((v, y))
                v += step

        last_y = float("inf")
        min_gap = fm.height() + 2
        for i, (freq, y) in enumerate(ticks):
            if abs(y - last_y) < min_gap:
                continue
            last_y = y
            painter.drawLine(QtCore.QPointF(plot_x - 4, y), QtCore.QPointF(plot_x, y))
            label = XAxisWidget._format_freq(freq)
            if i == len(ticks) - 1:
                label += "Hz"
            rect = QtCore.QRectF(2, y - fm.height() / 2.0, plot_x - 8, fm.height())
            painter.drawText(
                rect,
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                label,
            )

    def _paint_legend(
        self,
        painter: QtGui.QPainter,
        fm: QtGui.QFontMetrics,
        bar_left: int,
        plot_y: int,
        plot_h: int,
        legend_w: int,
    ) -> None:
        half_text = fm.height() / 2.0
        x = bar_left + _LEGEND_GAP
        top = plot_y + half_text
        bottom = plot_y + plot_h - half_text
        bar = QtCore.QRectF(x, top, _LEGEND_BAR_WIDTH, max(4.0, bottom - top))

        gradient = QtGui.QLinearGradient(bar.bottomLeft(), bar.topLeft())
        fractions = np.linspace(0.0, 1.0, _LEGEND_STOPS)
        for frac, (r, g, b, _a) in zip(fractions, self._cmap(fractions), strict=True):
            gradient.setColorAt(float(frac), QtGui.QColor.fromRgbF(float(r), float(g), float(b), 1.0))
        painter.fillRect(bar, gradient)
        painter.setPen(QtGui.QPen(_BORDER_COLOR, 1))
        painter.drawRect(bar)

        painter.setPen(_LEGEND_TEXT_COLOR)
        top_lbl, bot_lbl = self._legend_labels()
        text_x = bar.right() + _LEGEND_TEXT_GAP
        align = QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        painter.drawText(QtCore.QRectF(text_x, bar.top() - half_text, legend_w, 2 * half_text), align, top_lbl)
        painter.drawText(QtCore.QRectF(text_x, bar.bottom() - half_text, legend_w, 2 * half_text), align, bot_lbl)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._position_range_label()
