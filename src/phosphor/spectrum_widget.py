"""GPU-accelerated real-time spectrum plot widget."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtWidgets import QWidget

from .channel_plot import ChannelPlotWidget
from .constants import (
    DEFAULT_LINE_THICKNESS,
    DEFAULT_MAX_FPS,
    DEFAULT_N_COLUMNS,
    DEFAULT_N_VISIBLE,
    SOFT_CHANNEL_COLORS,
)
from .spectrum_buffer import SpectrumBuffer
from .x_axis import XAxisWidget

__all__ = ["SpectrumConfig", "SpectrumWidget"]


@dataclass
class SpectrumConfig:
    n_channels: int
    srate: float
    n_bins: int
    n_visible: int = DEFAULT_N_VISIBLE
    channel_labels: list[str] | None = None
    freq_min: float = 0.0
    freq_step: float | None = None
    display_freq_max: float | None = None
    log_freq: bool = False
    n_columns: int = DEFAULT_N_COLUMNS
    channel_order: str = "top_down"
    line_thickness: float = DEFAULT_LINE_THICKNESS
    colors: list[tuple[float, float, float, float]] | None = None
    amplitude_scale: float = 1.0
    autoscale: bool = True
    y_range: float | None = None
    center_rows: bool = True
    max_fps: float | None = DEFAULT_MAX_FPS


def _minmax_reduce_axis0(data: np.ndarray, n_columns: int) -> np.ndarray:
    """Reduce ``(n_bins, n_ch)`` to ``(n_columns, n_ch, 2)`` preserving per-column min/max."""
    n_bins = data.shape[0]
    edges = np.linspace(0, n_bins, n_columns + 1, dtype=int)
    starts = edges[:-1]
    ends = np.maximum(edges[1:], starts + 1)
    # Uniform stride fast path when bins divide cleanly or nearly cleanly.
    out = np.empty((n_columns, data.shape[1], 2), dtype=np.float32)
    for col in range(n_columns):
        chunk = data[starts[col] : ends[col]]
        out[col, :, 0] = np.nanmin(chunk, axis=0)
        out[col, :, 1] = np.nanmax(chunk, axis=0)
    return out


class SpectrumWidget(ChannelPlotWidget):
    """Embeddable QWidget that renders a GPU-accelerated multichannel spectrum plot.

    Usage::

        widget = SpectrumWidget(SpectrumConfig(n_channels=128, srate=30000.0, n_bins=512))
        widget.show()
        widget.push_data(magnitudes)  # shape (n_bins, n_channels)
    """

    def __init__(self, config: SpectrumConfig, parent: QWidget | None = None):
        super().__init__(
            n_channels=config.n_channels,
            n_visible=min(config.n_visible, config.n_channels),
            channel_labels=config.channel_labels,
            parent=parent,
        )
        self._config = config
        self._full_n_bins = max(1, int(config.n_bins))
        self._max_columns = max(2, int(config.n_columns))
        self._set_freq_grid(config.srate, self._full_n_bins, config.freq_min, config.freq_step)

        if config.display_freq_max is not None and config.display_freq_max > 0:
            self._display_freq_max = max(self._min_zoom_freq(), min(float(config.display_freq_max), self._nyquist))
        else:
            self._display_freq_max = self._nyquist
        self._log_x = bool(config.log_freq)
        self._last_magnitudes: np.ndarray | None = None

        # Frequency axis (Hz)
        self._freq_axis = XAxisWidget(self._display_freq_max, unit="Hz", parent=self)
        if self._log_x:
            self._freq_axis.set_log(True, self._log_freq_min)
        self.layout().addWidget(self._freq_axis)

        initial_bins = self._target_display_bins()
        self.spectrum_buffer = SpectrumBuffer(
            n_channels=config.n_channels,
            n_bins=initial_bins,
            n_visible=min(config.n_visible, config.n_channels),
            channel_order=config.channel_order,
            amplitude_scale=config.amplitude_scale,
            autoscale=config.autoscale,
            y_range=config.y_range,
            center_rows=config.center_rows,
        )
        self._buffer = self.spectrum_buffer
        self._palette = list(config.colors) if config.colors is not None else list(SOFT_CHANNEL_COLORS)
        self._line_thickness = config.line_thickness

        # Create initial graphics
        self._cached_version = -1
        self._cached_offset = -1
        self._multi_line = None
        self._z_offset_scale = 1.0
        self._y_min = -0.5
        self._y_max = 0.5
        self._setup_graphics()

        # Start rendering
        self._init_rendering()
        self.set_max_fps(config.max_fps)

    # ------------------------------------------------------------------
    # Frequency grid helpers
    # ------------------------------------------------------------------

    def _set_freq_grid(self, srate: float, n_bins: int, freq_min: float, freq_step: float | None) -> None:
        self._freq_origin = float(freq_min)
        if freq_step is not None and freq_step > 0:
            self._freq_step = float(freq_step)
            self._nyquist = self._freq_origin + self._freq_step * max(n_bins - 1, 1)
        else:
            self._nyquist = max(float(srate) / 2.0, 1e-6)
            self._freq_step = self._nyquist / max(n_bins - 1, 1) if n_bins > 1 else self._nyquist
        # Lowest positive frequency for logarithmic axis scaling (skip DC = 0 Hz).
        self._log_freq_min = max(self._freq_origin if self._freq_origin > 0 else self._freq_step, 1e-3)

    def _min_zoom_freq(self) -> float:
        return min(self._nyquist, max(self._log_freq_min * 4.0, self._freq_step * 4.0))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def log_freq(self) -> bool:
        return self._log_x

    def set_log_freq(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled != self._log_x:
            self._log_x = enabled
            self._sync_display()

    @property
    def display_freq_max(self) -> float:
        return self._display_freq_max

    def set_display_freq_max(self, freq_max: float) -> None:
        clamped = max(self._min_zoom_freq(), min(float(freq_max), self._nyquist))
        if clamped != self._display_freq_max:
            self._display_freq_max = clamped
            self._sync_display()

    def push_data(self, magnitudes: np.ndarray, timestamps=None) -> None:
        """Push pre-computed magnitudes. Shape ``(n_bins, n_channels)``, float32."""
        if magnitudes.size == 0:
            return
        arr = np.asarray(magnitudes, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        self._last_magnitudes = arr
        self._push_transformed(arr)

    def _push_transformed(self, magnitudes: np.ndarray) -> None:
        if self._log_x:
            reduced = self._resample_to_log(magnitudes)
        else:
            display_bins = self._linear_display_bins()
            sliced = magnitudes[:display_bins]
            if sliced.shape[0] > self._max_columns:
                reduced = _minmax_reduce_axis0(sliced, self._max_columns)
            else:
                reduced = sliced
        self.spectrum_buffer.push_data(reduced)

    def update_config(self, config: SpectrumConfig) -> None:
        """Update configuration at runtime."""
        self._config = config
        self._channel_labels = config.channel_labels
        self._full_n_bins = max(1, int(config.n_bins))
        self._max_columns = max(2, int(config.n_columns))
        self._set_freq_grid(config.srate, self._full_n_bins, config.freq_min, config.freq_step)
        self._display_freq_max = max(self._min_zoom_freq(), min(self._display_freq_max, self._nyquist))

        buf = self.spectrum_buffer
        if config.n_channels != buf.n_channels:
            buf.set_n_channels(config.n_channels)
            self._last_magnitudes = None

        new_vis = min(config.n_visible, config.n_channels)
        if new_vis != buf.n_visible:
            buf.set_n_visible(new_vis)

        self.set_max_fps(config.max_fps)
        self._sync_display()

    # ------------------------------------------------------------------
    # Graphics setup
    # ------------------------------------------------------------------

    def _visible_colors(self) -> list[tuple[float, float, float]]:
        buf = self.spectrum_buffer
        offset = buf.channel_offset
        return [self._channel_color(offset + i) for i in range(buf.n_visible)]

    def _apply_channel_colors(self) -> None:
        ml = self._multi_line
        buf = self.spectrum_buffer
        total = ml.colors.value.shape[0]
        stride = total // max(buf.n_visible, 1)
        rgba = np.ones((buf.n_visible, 4), dtype=np.float32)
        rgba[:, :3] = np.asarray(self._visible_colors(), dtype=np.float32)
        ml.colors[:] = np.repeat(rgba, stride, axis=0)[:total]
        self._cached_offset = buf.channel_offset

    def _setup_graphics(self) -> None:
        """Create or recreate MultiLineGraphic."""
        subplot = self._subplot

        if self._multi_line is not None:
            subplot.delete_graphic(self._multi_line)
            self._multi_line = None

        buf = self.spectrum_buffer
        data = buf.get_multiline_data(self._display_freq_max)

        colors = self._visible_colors()
        self._cached_offset = buf.channel_offset

        self._multi_line = subplot.add_multi_line(
            data,
            colors=colors,
            z_offset_scale=self._z_offset_scale,
            thickness=self._line_thickness,
        )

        y_bottom = 0.0
        y_top = (buf.n_visible - 1) * self._z_offset_scale
        margin = max((y_top - y_bottom) * 0.05, 0.5)
        self._y_min = y_bottom - margin
        self._y_max = y_top + margin

        self._cached_version = buf.version

    # ------------------------------------------------------------------
    # Rendering (animation callback)
    # ------------------------------------------------------------------

    def _update_graphics(self) -> None:
        buf = self.spectrum_buffer

        if buf.channel_offset != self._cached_offset and buf.version == self._cached_version:
            self._apply_channel_colors()

        if buf.version != self._cached_version:
            self._setup_graphics()
            return

        result = buf.get_dirty_multiline_range(self._display_freq_max)
        if result is not None:
            data_slice, bin_start, n_bins = result
            idx_start = bin_start * 2
            idx_end = (bin_start + n_bins) * 2
            self._multi_line.data[:, idx_start:idx_end] = data_slice

    def _apply_auto_scale(self) -> None:
        """Set camera bounds analytically from known data layout (avoids GPU readback)."""
        buf = self.spectrum_buffer
        cam = self._subplot.camera
        cam.width = max(self._display_freq_max, 1e-6)
        cam.height = max(self._y_max - self._y_min, 1e-6)
        cam.world.position = (
            self._display_freq_max / 2.0,
            (self._y_min + self._y_max) / 2.0,
            (buf.n_visible - 1) / 2.0,
        )

    # ------------------------------------------------------------------
    # Keyboard controls
    # ------------------------------------------------------------------

    def _on_key_down(self, key: str) -> None:
        if key == ",":
            self._freq_zoom(0.5)
        elif key == ".":
            self._freq_zoom(2.0)
        elif key in ("l", "L"):
            self.set_log_freq(not self._log_x)
        else:
            super()._on_key_down(key)

    def _on_ctrl_scroll(self, delta: float) -> None:
        factor = 0.5 if delta > 0 else 2.0
        self._freq_zoom(factor)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _freq_zoom(self, factor: float) -> None:
        self.set_display_freq_max(self._display_freq_max * factor)

    def _linear_display_bins(self) -> int:
        """Number of linear source bins covering ``freq_origin .. _display_freq_max``."""
        if self._freq_step <= 0:
            return self._full_n_bins
        n = int(round((self._display_freq_max - self._freq_origin) / self._freq_step)) + 1
        return max(2, min(self._full_n_bins, n))

    def _target_display_bins(self) -> int:
        if self._log_x:
            return min(self._full_n_bins, self._max_columns)
        return min(self._linear_display_bins(), self._max_columns)

    def _sync_display(self) -> None:
        """Synchronize buffer size, frequency axis, and cached data after range or scale change."""
        n_bins = self._target_display_bins()
        if self._log_x:
            self._freq_axis.set_log(True, self._log_freq_min)
        else:
            self._freq_axis.set_log(False)

        self.spectrum_buffer.set_n_bins(n_bins)
        self._freq_axis.set_range(self._display_freq_max)
        if self._last_magnitudes is not None:
            self._push_transformed(self._last_magnitudes)
        self._update_range_label()

    def _resample_to_log(self, magnitudes: np.ndarray) -> np.ndarray:
        """Resample linearly-spaced bins into log-spaced columns, preserving peaks where compressed."""
        src_n = magnitudes.shape[0]
        dst_n = min(self._full_n_bins, self._max_columns)
        f_min = self._log_freq_min
        f_max = max(self._display_freq_max, f_min * 1.01)

        dst_freqs = np.geomspace(f_min, f_max, dst_n)
        idx = (dst_freqs - self._freq_origin) / max(self._freq_step, 1e-12)
        idx = np.clip(idx, 0.0, src_n - 1.0)
        lo = np.floor(idx).astype(int)
        hi = np.minimum(lo + 1, src_n - 1)
        frac = (idx - lo).astype(np.float32)

        # Interpolated values give smooth curves at low frequencies where bins are sparse.
        interp = magnitudes[lo] * (1.0 - frac)[:, None] + magnitudes[hi] * frac[:, None]

        # Where multiple source bins map into one log column (high frequencies),
        # keep min/max envelope so narrow tonal peaks (e.g. 60 Hz harmonics) survive.
        if src_n > dst_n:
            edges = np.geomspace(f_min, f_max, dst_n + 1)
            raw_edges = np.round((edges - self._freq_origin) / max(self._freq_step, 1e-12)).astype(int)
            bin_edges = np.clip(raw_edges, 0, src_n)
            spans = bin_edges[1:] - bin_edges[:-1]
            if np.any(spans > 1):
                out = np.empty((dst_n, magnitudes.shape[1], 2), dtype=np.float32)
                out[..., 0] = interp
                out[..., 1] = interp
                for col in np.flatnonzero(spans > 1):
                    chunk = magnitudes[bin_edges[col] : bin_edges[col + 1]]
                    if chunk.shape[0] > 0:
                        out[col, :, 0] = np.nanmin(chunk, axis=0)
                        out[col, :, 1] = np.nanmax(chunk, axis=0)
                return out
        return interp
