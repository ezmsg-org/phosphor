"""CPU-side circular time-frequency buffer for a single-channel sweeping spectrogram."""

from __future__ import annotations

import math
import threading

import numpy as np

__all__ = ["SpectrogramBuffer"]


class SpectrogramBuffer:
    """Single-channel sweeping ring buffer of raw linear-frequency spectra.

    Duck-types the buffer contract expected by :class:`ChannelPlotControlsWidget`
    so the same channel-cycling controls and shortcuts work identically across
    sweep, spectrum, and spectrogram views:

    * ``single_channel = True`` / ``n_visible = 1``
    * ``channel_offset`` selects which channel is recorded (``0 .. n_channels - 1``)
    * ``page_step`` defines the channel jump for PageUp / PageDown (default 8)
    * ``display_dur`` controls the horizontal sweep span in seconds
    * ``autoscale`` / ``vmin`` / ``vmax`` / ``set_color_range`` control colour mapping
    """

    single_channel: bool = True
    page_step: int = 8

    def __init__(
        self,
        n_channels: int,
        n_bins: int,
        step_rate: float,
        *,
        display_dur: float = 10.0,
        max_columns: int = 1024,
        channel_index: int = 0,
        autoscale: bool = True,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> None:
        self.n_channels = max(1, int(n_channels))
        self.n_bins = max(1, int(n_bins))
        self.step_rate = max(float(step_rate), 1e-6)
        self.display_dur = max(float(display_dur), self._min_display_dur())
        self._max_columns = max(2, int(max_columns))
        self.n_visible = 1
        self.channel_offset = max(0, min(int(channel_index), self.n_channels - 1))

        self._autoscale = bool(autoscale)
        self._vmin = -80.0 if vmin is None or not math.isfinite(vmin) else float(vmin)
        self._vmax = 0.0 if vmax is None or not math.isfinite(vmax) else float(vmax)
        if self._vmin >= self._vmax:
            self._vmax = self._vmin + 1.0
        if vmin is not None and vmax is not None and not autoscale:
            self._autoscale = False

        self._lock = threading.Lock()
        self._version = 0
        self._allocate()

    def _min_display_dur(self) -> float:
        return max(0.5, 2.0 / self.step_rate)

    def _columns_for_dur(self, dur: float) -> int:
        raw = max(2, int(round(dur * self.step_rate)))
        return min(self._max_columns, raw)

    def _allocate(self) -> None:
        self.n_columns = self._columns_for_dur(self.display_dur)
        # How many incoming spectra collapse into one display column when
        # display_dur * step_rate exceeds max_columns.
        self._frames_per_col = max(1.0, (self.display_dur * self.step_rate) / self.n_columns)
        self.history = np.full((self.n_columns, self.n_bins), np.nan, dtype=np.float32)
        self.write_col = 0
        self._frame_count = 0
        self._full_dirty = True
        self._dirty_cols: list[int] = []
        self._version += 1

    # ------------------------------------------------------------------
    # Public mutators
    # ------------------------------------------------------------------

    def push_data(self, spectra: np.ndarray) -> None:
        """Push one spectrum ``(n_bins, n_channels)`` or a batch ``(n_frames, n_bins, n_channels)``."""
        if spectra.size == 0:
            return
        arr = np.asarray(spectra, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :, np.newaxis]
        elif arr.ndim == 2:
            arr = arr[np.newaxis, :, :]

        with self._lock:
            ch = min(self.channel_offset, arr.shape[2] - 1)
            frames = arr[:, :, ch]  # (n_frames, n_bins_in)
            if frames.shape[1] != self.n_bins:
                if frames.shape[1] > self.n_bins:
                    frames = frames[:, : self.n_bins]
                else:
                    frames = np.pad(frames, ((0, 0), (0, self.n_bins - frames.shape[1])), constant_values=np.nan)

            gap = max(1, self.n_columns // 80) if self.n_columns >= 16 else 0
            old_vmin, old_vmax = self._vmin, self._vmax

            for frame in frames:
                col = int(self._frame_count / self._frames_per_col) % self.n_columns
                prev_col = int(max(0, self._frame_count - 1) / self._frames_per_col) % self.n_columns
                is_new_col = self._frame_count == 0 or col != prev_col

                clean = np.where(np.isfinite(frame), frame, np.nan)
                if is_new_col or np.all(np.isnan(self.history[col])):
                    self.history[col] = clean
                else:
                    # Multiple frames landing in the same column: keep peak power so transients survive.
                    self.history[col] = np.fmax(self.history[col], clean)

                self._dirty_cols.append(col)
                self.write_col = (col + 1) % self.n_columns
                for g in range(gap):
                    clear_col = (self.write_col + g) % self.n_columns
                    self.history[clear_col] = np.nan
                    self._dirty_cols.append(clear_col)
                self._frame_count += 1

            if self._autoscale:
                self._fit_color_range()
                if abs(self._vmin - old_vmin) > 1e-6 * max(1.0, abs(old_vmin)) or abs(
                    self._vmax - old_vmax
                ) > 1e-6 * max(1.0, abs(old_vmax)):
                    self._full_dirty = True

    def clear(self) -> None:
        with self._lock:
            self.history.fill(np.nan)
            self.write_col = 0
            self._frame_count = 0
            self._full_dirty = True
            self._dirty_cols.clear()

    def set_channel_offset(self, offset: int) -> None:
        with self._lock:
            offset = max(0, min(int(offset), self.n_channels - 1))
            if offset != self.channel_offset:
                self.channel_offset = offset
                self.history.fill(np.nan)
                self.write_col = 0
                self._frame_count = 0
                self._full_dirty = True
                self._dirty_cols.clear()
                self._version += 1

    def set_n_visible(self, _n: int) -> None:
        # Spectrogram always displays a single channel.
        pass

    def set_n_channels(self, n: int) -> None:
        with self._lock:
            n = max(1, int(n))
            if n != self.n_channels:
                self.n_channels = n
                new_off = min(self.channel_offset, self.n_channels - 1)
                if new_off != self.channel_offset:
                    self.channel_offset = new_off
                    self.history.fill(np.nan)
                    self.write_col = 0
                    self._frame_count = 0
                    self._full_dirty = True
                    self._dirty_cols.clear()
                self._version += 1

    def set_display_dur(self, dur: float) -> None:
        with self._lock:
            dur = max(self._min_display_dur(), float(dur))
            if math.isclose(dur, self.display_dur, rel_tol=1e-6):
                return
            old_hist = self.history
            old_cols = self.n_columns
            old_write = self.write_col
            old_frames = self._frame_count

            self.display_dur = dur
            new_cols = self._columns_for_dur(dur)
            self.n_columns = new_cols
            self._frames_per_col = max(1.0, (self.display_dur * self.step_rate) / self.n_columns)
            new_hist = np.full((new_cols, self.n_bins), np.nan, dtype=np.float32)

            if old_frames > 0:
                # Re-order existing columns oldest -> newest and copy the most recent tail.
                ordered = np.roll(old_hist, -old_write, axis=0)
                keep = min(old_cols, new_cols)
                tail = ordered[-keep:]
                new_hist[:keep] = tail
                self.write_col = keep % new_cols
                self._frame_count = int(round(keep * self._frames_per_col))
            else:
                self.write_col = 0
                self._frame_count = 0

            self.history = new_hist
            self._full_dirty = True
            self._dirty_cols.clear()
            self._version += 1

    # ------------------------------------------------------------------
    # Colour scale controls
    # ------------------------------------------------------------------

    @property
    def autoscale(self) -> bool:
        return self._autoscale

    @property
    def vmin(self) -> float:
        return self._vmin

    @property
    def vmax(self) -> float:
        return self._vmax

    @property
    def color_range(self) -> tuple[float, float]:
        return self._vmin, self._vmax

    def set_autoscale(self, enabled: bool) -> None:
        enabled = bool(enabled)
        with self._lock:
            if enabled == self._autoscale:
                return
            self._autoscale = enabled
            if enabled:
                self._fit_color_range()
            self._full_dirty = True

    def set_color_range(self, vmin: float, vmax: float) -> None:
        vmin, vmax = float(vmin), float(vmax)
        if not (math.isfinite(vmin) and math.isfinite(vmax)):
            raise ValueError(f"color range must be finite, got ({vmin!r}, {vmax!r})")
        if vmin > vmax:
            vmin, vmax = vmax, vmin
        if vmin == vmax:
            vmax = vmin + 1.0
        with self._lock:
            self._autoscale = False
            self._vmin = vmin
            self._vmax = vmax
            self._full_dirty = True

    def scale_color_range(self, factor: float) -> None:
        """Zoom the colour span about its midpoint (factor > 1 narrows span / boosts contrast)."""
        factor = max(float(factor), 1e-6)
        with self._lock:
            mid = 0.5 * (self._vmin + self._vmax)
            half = max(0.5 * (self._vmax - self._vmin) / factor, 1e-6)
            self._autoscale = False
            self._vmin = mid - half
            self._vmax = mid + half
            self._full_dirty = True

    def _fit_color_range(self) -> None:
        finite = self.history[np.isfinite(self.history)]
        if finite.size == 0:
            return
        lo = float(np.min(finite))
        hi = float(np.max(finite))
        if hi <= lo:
            hi = lo + 1.0
        self._vmin = lo
        self._vmax = hi

    # ------------------------------------------------------------------
    # Snapshot for painting
    # ------------------------------------------------------------------

    @property
    def version(self) -> int:
        return self._version

    def consume_dirty(self) -> tuple[bool, list[int], np.ndarray, int, float, float]:
        """Return ``(full_dirty, dirty_cols, history_view, write_col, vmin, vmax)`` and clear flags."""
        with self._lock:
            full = self._full_dirty
            cols = list(dict.fromkeys(self._dirty_cols)) if not full else []
            self._full_dirty = False
            self._dirty_cols.clear()
            return full, cols, self.history.copy(), self.write_col, self._vmin, self._vmax
