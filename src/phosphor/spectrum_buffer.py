"""CPU-side buffer for pre-computed spectrum magnitudes (no FFT, no smoothing)."""

from __future__ import annotations

import math
import threading

import numpy as np


class SpectrumBuffer:
    """Storage buffer for pre-computed multichannel spectra.

    Retains all channels in memory so scrolling immediately displays stored
    spectra without waiting for the next update, and exposes the same
    amplitude/autoscale/row-centering interface as :class:`SweepBuffer` so
    :class:`ChannelPlotControlsWidget` and calibration overlays work uniformly.
    """

    def __init__(
        self,
        n_channels: int,
        n_bins: int,
        n_visible: int = 64,
        *,
        channel_order: str = "top_down",
        amplitude_scale: float = 1.0,
        autoscale: bool = True,
        y_range: float | None = None,
        center_rows: bool = True,
    ):
        self.n_channels = max(1, int(n_channels))
        self.n_bins = max(1, int(n_bins))
        self.n_visible = max(1, min(int(n_visible), self.n_channels))
        self.channel_offset = 0
        self.channel_order = channel_order

        self._amplitude_scale = max(float(amplitude_scale), 1e-6)
        self._autoscale = True
        self._y_scale = 1.0
        self._center_rows = bool(center_rows)

        self._lock = threading.Lock()
        self._version = 0

        self._allocate()

        if y_range is not None and math.isfinite(y_range) and y_range > 0:
            self.set_y_range(y_range)
            self._amplitude_scale = max(float(amplitude_scale), 1e-6)
            self._y_scale /= self._amplitude_scale
        self._autoscale = bool(autoscale)

    # ------------------------------------------------------------------
    # Alias so widgets can use n_columns generically
    # ------------------------------------------------------------------

    @property
    def n_columns(self) -> int:
        return self.n_bins

    # ------------------------------------------------------------------
    # Buffer allocation
    # ------------------------------------------------------------------

    def _allocate(self) -> None:
        self.display_mins = np.zeros((self.n_bins, self.n_channels), dtype=np.float32)
        self.display_maxs = np.zeros((self.n_bins, self.n_channels), dtype=np.float32)
        self._has_data = False
        self._ch_mid = np.zeros((self.n_visible, 1), dtype=np.float32)

        self._dirty_start: int | None = None
        self._dirty_end: int | None = None

        self._version += 1

    # ------------------------------------------------------------------
    # Public mutators
    # ------------------------------------------------------------------

    def push_data(self, magnitudes: np.ndarray) -> None:
        """Push pre-computed spectra.

        Accepts ``(n_bins, n_channels)`` (point values) or
        ``(n_bins, n_channels, 2)`` (pre-reduced ``(min, max)`` envelope per
        display column, preserving narrow spectral peaks when ``n_bins`` exceeds
        screen width).
        """
        if magnitudes.size == 0:
            return

        with self._lock:
            arr = np.asarray(magnitudes, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, np.newaxis]
            is_env = arr.ndim == 3 and arr.shape[2] == 2

            n_ch = arr.shape[1]
            if n_ch < self.n_channels:
                pad_w = (
                    ((0, 0), (0, self.n_channels - n_ch), (0, 0)) if is_env else ((0, 0), (0, self.n_channels - n_ch))
                )
                arr = np.pad(arr, pad_w)
            elif n_ch > self.n_channels:
                arr = arr[:, : self.n_channels]

            if arr.shape[0] != self.n_bins:
                arr = arr[: self.n_bins]
                if arr.shape[0] < self.n_bins:
                    pad_b = (
                        ((0, self.n_bins - arr.shape[0]), (0, 0), (0, 0))
                        if is_env
                        else ((0, self.n_bins - arr.shape[0]), (0, 0))
                    )
                    arr = np.pad(arr, pad_b)

            if not np.all(np.isfinite(arr)):
                arr = np.where(np.isfinite(arr), arr, np.nan)

            if is_env:
                self.display_mins[:] = arr[..., 0]
                self.display_maxs[:] = arr[..., 1]
            else:
                self.display_mins[:] = arr
                self.display_maxs[:] = arr

            self._has_data = True
            self._dirty_start = 0
            self._dirty_end = self.n_bins - 1

    def set_n_channels(self, n: int) -> None:
        with self._lock:
            n = max(1, int(n))
            if n != self.n_channels:
                self.n_channels = n
                self.n_visible = max(1, min(self.n_visible, self.n_channels))
                self.channel_offset = min(self.channel_offset, max(0, self.n_channels - self.n_visible))
                self._allocate()

    def set_channel_offset(self, offset: int) -> None:
        with self._lock:
            offset = max(0, min(int(offset), self.n_channels - self.n_visible))
            if offset != self.channel_offset:
                self.channel_offset = offset
                if self._autoscale and self._has_data:
                    self._y_scale = self._compute_y_scale()
                self._ch_mid = self._compute_ch_mid(self._y_scale)
                self._mark_all_dirty()

    def set_n_visible(self, n: int) -> None:
        with self._lock:
            n = max(1, min(int(n), self.n_channels))
            if n != self.n_visible:
                self.n_visible = n
                self.channel_offset = min(self.channel_offset, self.n_channels - self.n_visible)
                self._ch_mid = self._compute_ch_mid(self._y_scale)
                self._mark_all_dirty()
                self._version += 1

    def set_n_bins(self, n_bins: int) -> None:
        with self._lock:
            n_bins = max(1, int(n_bins))
            if n_bins != self.n_bins:
                self.n_bins = n_bins
                self._allocate()

    # ------------------------------------------------------------------
    # Amplitude / scale controls (matching SweepBuffer)
    # ------------------------------------------------------------------

    @property
    def amplitude_scale(self) -> float:
        return self._amplitude_scale

    def set_amplitude_scale(self, scale: float) -> None:
        scale = max(float(scale), 1e-6)
        with self._lock:
            if scale != self._amplitude_scale:
                self._amplitude_scale = scale
                self._mark_all_dirty()

    @property
    def autoscale(self) -> bool:
        return self._autoscale

    def set_autoscale(self, enabled: bool) -> None:
        enabled = bool(enabled)
        with self._lock:
            if enabled == self._autoscale:
                return
            self._autoscale = enabled
            if enabled:
                self._amplitude_scale = 1.0
                if self._has_data:
                    self._y_scale = self._compute_y_scale()
                self._ch_mid = self._compute_ch_mid(self._y_scale)
                self._mark_all_dirty()

    @property
    def y_range(self) -> float:
        """Half-row span in data units (each row spans ±y_range)."""
        return 0.5 / (self._y_scale * self._amplitude_scale)

    def set_y_range(self, y_range: float) -> None:
        y_range = float(y_range)
        if not math.isfinite(y_range) or y_range <= 0:
            raise ValueError(f"y_range must be positive and finite, got {y_range!r}")
        with self._lock:
            self._autoscale = False
            self._amplitude_scale = 1.0
            self._y_scale = 0.5 / y_range
            self._ch_mid = self._compute_ch_mid(self._y_scale)
            self._mark_all_dirty()

    @property
    def center_rows(self) -> bool:
        return self._center_rows

    def set_center_rows(self, enabled: bool) -> None:
        enabled = bool(enabled)
        with self._lock:
            if enabled != self._center_rows:
                self._center_rows = enabled
                self._ch_mid = self._compute_ch_mid(self._y_scale)
                self._mark_all_dirty()

    # ------------------------------------------------------------------
    # Properties and MultiLine data
    # ------------------------------------------------------------------

    @property
    def version(self) -> int:
        return self._version

    def _mark_all_dirty(self) -> None:
        self._dirty_start = 0
        self._dirty_end = self.n_bins - 1

    def _visible(self) -> slice:
        return slice(self.channel_offset, self.channel_offset + self.n_visible)

    def _visible_mid_and_halfspan(self) -> tuple[np.ndarray, float]:
        """Per-channel midpoint and maximum visible half-span (finite values only)."""
        vis_min = self.display_mins[:, self._visible()]
        vis_max = self.display_maxs[:, self._visible()]
        finite = np.isfinite(vis_min) & np.isfinite(vis_max)
        if not np.any(finite):
            return np.zeros(self.n_visible, dtype=np.float32), 0.0
        has_ch = np.any(finite, axis=0)
        mins = np.zeros(self.n_visible, dtype=np.float32)
        maxs = np.zeros(self.n_visible, dtype=np.float32)
        if np.any(has_ch):
            mins[has_ch] = np.nanmin(vis_min[:, has_ch], axis=0)
            maxs[has_ch] = np.nanmax(vis_max[:, has_ch], axis=0)
        mid = 0.5 * (mins + maxs)
        if self._center_rows:
            halfspan = float(np.max(0.5 * (maxs - mins)))
        else:
            halfspan = float(max(np.max(np.abs(mins)), np.max(np.abs(maxs))))
        return mid, halfspan

    def _compute_y_scale(self) -> float:
        """Compute normalization scale fitting visible swing into ±0.5. Must hold ``_lock``."""
        _mid, halfspan = self._visible_mid_and_halfspan()
        if not halfspan > 0:
            return self._y_scale
        return 0.5 / halfspan

    def _compute_ch_mid(self, scale: float) -> np.ndarray:
        if not self._center_rows:
            return np.zeros((self.n_visible, 1), dtype=np.float32)
        mid, _ = self._visible_mid_and_halfspan()
        return (mid * scale).astype(np.float32).reshape(-1, 1)

    def _build_multiline_array(self, mins, maxs, bin_indices, freq_max, scale) -> np.ndarray:
        """Build a ``[n_visible, 2*n_bins, 3]`` array. Must hold ``_lock``."""
        vis_min = mins[:, self._visible()]
        vis_max = maxs[:, self._visible()]
        n_bins = vis_min.shape[0]
        out = np.zeros((self.n_visible, 2 * n_bins, 3), dtype=np.float32)
        bin_x = bin_indices.astype(np.float32) / max(self.n_bins - 1, 1) * freq_max
        out[:, 0::2, 0] = bin_x[np.newaxis, :]
        out[:, 1::2, 0] = bin_x[np.newaxis, :]

        amp = self._amplitude_scale
        ch_mid = self._ch_mid
        y_min = np.nan_to_num((vis_min.T * scale - ch_mid) * amp, nan=0.0)
        y_max = np.nan_to_num((vis_max.T * scale - ch_mid) * amp, nan=0.0)
        out[:, 0::2, 1] = y_min
        out[:, 1::2, 1] = y_max

        if self.channel_order == "top_down":
            z_indices = (self.n_visible - 1) - np.arange(self.n_visible)
        else:
            z_indices = np.arange(self.n_visible)
        out[:, :, 2] = z_indices[:, np.newaxis]
        return out

    def get_multiline_data(self, freq_max: float) -> np.ndarray:
        """Full data shaped ``[n_visible, 2*n_bins, 3]`` for fastplotlib MultiLineGraphic."""
        with self._lock:
            if self._autoscale and self._has_data:
                self._y_scale = self._compute_y_scale()
            self._ch_mid = self._compute_ch_mid(self._y_scale)
            out = self._build_multiline_array(
                self.display_mins, self.display_maxs, np.arange(self.n_bins), freq_max, self._y_scale
            )
            self._dirty_start = None
            self._dirty_end = None
            return out

    def get_dirty_multiline_range(self, freq_max: float) -> tuple[np.ndarray, int, int] | None:
        """Incremental update for dirty bin range.

        Returns ``(data_slice, bin_start, n_bins)`` or ``None`` if clean.
        """
        with self._lock:
            if self._dirty_start is None:
                return None

            if self._autoscale and self._has_data:
                new_scale = self._compute_y_scale()
                if self._y_scale <= 0 or abs(new_scale - self._y_scale) / self._y_scale > 0.15:
                    self._y_scale = new_scale
            self._ch_mid = self._compute_ch_mid(self._y_scale)

            start = self._dirty_start
            end = self._dirty_end
            self._dirty_start = None
            self._dirty_end = None

            if end is not None and end >= start:
                n_bins = end - start + 1
                out = self._build_multiline_array(
                    self.display_mins[start : end + 1],
                    self.display_maxs[start : end + 1],
                    np.arange(start, end + 1),
                    freq_max,
                    self._y_scale,
                )
                return out, start, n_bins

            out = self._build_multiline_array(
                self.display_mins, self.display_maxs, np.arange(self.n_bins), freq_max, self._y_scale
            )
            return out, 0, self.n_bins
