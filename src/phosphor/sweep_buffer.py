"""CPU-side circular buffer with incremental min/max downsampling."""

import threading
import warnings
from collections import deque
from dataclasses import dataclass

import numpy as np

from .constants import DEFAULT_MAX_EVENTS, TIME_JUMP_TOLERANCE


@dataclass
class SweepEvent:
    t_elapsed: float  # absolute elapsed seconds (same clock as data)
    channel: int | None = None  # None = full-height; int = specific channel (0-based)
    label: str = ""
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)


class SweepBuffer:
    def __init__(
        self,
        n_channels: int,
        srate: float,
        display_dur: float,
        n_columns: int,
        n_visible: int,
        max_events: int = DEFAULT_MAX_EVENTS,
        channel_order: str = "top_down",
        amplitude_scale: float = 1.0,
        envelope: bool = False,
        autoscale: bool = True,
        y_range: float | None = None,
        center_rows: bool = False,
    ):
        # When True, pushed data is ``(n_samples, n_channels, 2)`` -- a
        # already-reduced (min, max) pair per sample rather than a raw value.
        # See :meth:`push_data`.
        self.envelope = bool(envelope)
        self.n_channels = n_channels
        self.srate = srate
        self.display_dur = display_dur
        self._configured_n_columns = n_columns
        self.n_columns = n_columns
        self.n_visible = min(n_visible, n_channels)
        self.channel_offset = 0
        # ``top_down``: channel index 0 at the top of the plot, growing downward.
        # ``bottom_up``: channel 0 at the bottom (legacy / scientific default).
        self.channel_order = channel_order
        # Multiplier applied to displayed sample values *after* the data-driven
        # autoscale. >1 makes waves taller (may clip into adjacent rows);
        # <1 makes them flatter. Channel row positions are not affected.
        self._amplitude_scale = float(amplitude_scale)
        # Data-driven normalization (``_y_scale``) refits to the visible peak
        # while True; when False it is frozen, so only the user moves the scale.
        self._autoscale = True
        self._y_scale = 1.0
        # False draws each trace from its row's baseline, so a real DC offset
        # shows at its true size; True centres each row on its own signal.
        self._center_rows = bool(center_rows)

        self._lock = threading.Lock()
        self._version = 0

        # Time tracking — _elapsed holds the current time in whatever basis
        # the caller uses (sample-counting by default, or external timestamps).
        self._elapsed: float = 0.0

        # Event storage: [event, sample index] pairs. The index counts samples
        # since allocation and is set once, when the event's time is matched to
        # a sample (-1 until then). The line is then drawn at that sample, so it
        # cannot move against the data whatever the timestamps do afterwards.
        self._events: deque[list] = deque(maxlen=max_events)
        self._events_dirty: bool = False

        self._allocate()

        # Initial fixed range (validated even when autoscale will refit it).
        if y_range is not None:
            self.set_y_range(y_range)
            # A restored view keeps its zoom; only a range the user types resets it.
            self._amplitude_scale = float(amplitude_scale)
            self._y_scale /= self._amplitude_scale
        self._autoscale = bool(autoscale)

    # ------------------------------------------------------------------
    # Buffer allocation
    # ------------------------------------------------------------------

    def _allocate(self):
        """Allocate / reallocate all internal buffers."""
        self._samples_since_alloc = 0
        self.total_raw_samples = max(int(round(self.srate * self.display_dur)), 1)
        self.n_columns = min(self._configured_n_columns, self.total_raw_samples)
        self.samples_per_column = self.total_raw_samples / self.n_columns

        # Every channel is buffered, not just the visible window. Scrolling is
        # then a change of which slice is drawn, with no reallocation and
        # nothing lost -- the alternative is that a channel scrolled into view
        # has no history, because it was discarded on arrival.
        raw_shape = (self.total_raw_samples, self.n_channels)
        if self.envelope:
            raw_shape += (2,)
        self.raw_buffer = np.zeros(raw_shape, dtype=np.float32)
        self.display_mins = np.zeros((self.n_columns, self.n_channels), dtype=np.float32)
        self.display_maxs = np.zeros((self.n_columns, self.n_channels), dtype=np.float32)

        # Time of each sample in raw_buffer, at the same ring position.
        self._times = np.full(self.total_raw_samples, np.nan)

        self.write_pos = 0
        self.sweep_col = 0
        # Sample index at which the samples on screen became continuous; an
        # event is only matched to samples from here on. The ring is empty
        # again, so every event goes back to waiting for its sample.
        self._continuous_index = 0
        self._unpin_events()

        self._dirty_start: int | None = None
        self._dirty_end: int | None = None
        self._events_dirty = True
        # Sweep count the autoscale last fitted at; see get_dirty_multiline_range.
        self._fit_sweep = 0
        # Per-channel midpoint cache (refreshed on every full rebuild).
        self._ch_mid = np.zeros((self.n_visible, 1), dtype=np.float32)

        self._version += 1

    # ------------------------------------------------------------------
    # Public mutators (called from data-source thread or UI thread)
    # ------------------------------------------------------------------

    def push_data(self, data: np.ndarray, timestamps=None) -> None:
        """Push new samples. data shape: (n_samples, n_channels). Thread-safe.

        In ``envelope`` mode the shape is ``(n_samples, n_channels, 2)``, where
        the trailing pair is an already-reduced ``(min, max)`` for that sample's
        interval. That is the shape a min/max decimator upstream produces, and
        feeding it here means the reduction happens once, near the source,
        instead of shipping the full-rate signal across a process boundary only
        to discard most of it. Column reduction then takes the min of the mins
        and the max of the maxes, which is the same envelope at a coarser
        resolution -- so the display is identical to what the raw signal would
        have drawn, as long as the upstream buckets are finer than a column.

        The buffer's ``srate`` describes the stream being pushed, so in envelope
        mode it is the *bucket* rate, not the rate before decimation. Sizing
        from the pre-decimation rate would make the ring ``factor`` times longer
        than the data arriving to fill it, and the sweep would sit mostly empty.

        *timestamps* sets the time basis for event alignment:

        - ``None`` — elapsed time increments by ``n_samples / srate``.
        - scalar — time of the first sample; elapsed becomes
          ``scalar + n_samples / srate``.
        - iterable of length *n_samples* — per-sample times; elapsed
          becomes the last entry.
        """
        if data.size == 0:
            return

        with self._lock:
            if self.envelope:
                if data.ndim != 3 or data.shape[2] != 2:
                    raise ValueError(
                        f"envelope buffer expects (n_samples, n_channels, 2), got {data.shape}. "
                        "Build the buffer with envelope=False to push raw samples."
                    )
            elif data.ndim == 1:
                data = data[:, np.newaxis]
            elif data.ndim != 2:
                raise ValueError(f"expected (n_samples, n_channels), got {data.shape}. Did you mean envelope=True?")

            n_samples = n_pushed = data.shape[0]
            n_ch = data.shape[1]

            # Handle channel count mismatch. Pad/trim the channel axis only;
            # any trailing envelope axis rides along untouched.
            if n_ch < self.n_channels:
                pad = [(0, 0)] * data.ndim
                pad[1] = (0, self.n_channels - n_ch)
                data = np.pad(data, pad)
            elif n_ch > self.n_channels:
                data = data[:, : self.n_channels]

            vis_data = data.astype(np.float32, copy=False)

            # Per-sample times, whichever way the caller gave them.
            previous_end = self._elapsed
            if timestamps is None or np.ndim(timestamps) == 0:
                first_t = previous_end if timestamps is None else float(timestamps)
                times = first_t + np.arange(n_pushed) / self.srate
            else:
                times = np.asarray(timestamps, dtype=float)
            first_t = float(times[0])  # before truncation: it dates a jump

            # Truncate if more data than one full sweep
            if n_samples > self.total_raw_samples:
                vis_data = vis_data[-self.total_raw_samples :]
                times = times[-self.total_raw_samples :]
                n_samples = self.total_raw_samples

            # Track column range before writing
            first_col = self._col_for_pos(self.write_pos)

            # Write into circular raw buffer
            remaining = n_samples
            src_off = 0
            while remaining > 0:
                space = self.total_raw_samples - self.write_pos
                chunk = min(remaining, space)
                self.raw_buffer[self.write_pos : self.write_pos + chunk] = vis_data[src_off : src_off + chunk]
                self._times[self.write_pos : self.write_pos + chunk] = times[src_off : src_off + chunk]
                self.write_pos = (self.write_pos + chunk) % self.total_raw_samples
                remaining -= chunk
                src_off += chunk

            # Determine last affected column
            last_pos = (self.write_pos - 1) % self.total_raw_samples
            last_col = self._col_for_pos(last_pos)

            # Recompute affected display columns
            if last_col >= first_col:
                self._recompute_columns(first_col, last_col - first_col + 1)
            else:
                self._recompute_columns(first_col, self.n_columns - first_col)
                self._recompute_columns(0, last_col + 1)

            # Update sweep cursor
            self.sweep_col = self._col_for_pos(self.write_pos)

            # Track elapsed time and write position
            base = self._samples_since_alloc
            self._samples_since_alloc += n_samples
            # Last sample + one period: the exclusive end of the data.
            self._elapsed = float(times[-1]) + 1.0 / self.srate
            half = 0.5 / self.srate
            if abs(first_t - previous_end) > TIME_JUMP_TOLERANCE:
                # A new time base: what was matched belongs to the old one.
                self._continuous_index = base
                self._unpin_events()
                after = float(times[0]) - half
            else:
                # Anything earlier was already offered to the samples before.
                after = previous_end - 1.0 / self.srate + half
            self._pin_events(times, base, after)

            # Mark dirty
            self._mark_dirty(first_col, last_col)

    def set_n_channels(self, n: int) -> None:
        with self._lock:
            if n != self.n_channels:
                self.n_channels = n
                self.n_visible = min(self.n_visible, self.n_channels)
                self.channel_offset = min(self.channel_offset, max(0, self.n_channels - self.n_visible))
                self._allocate()

    def set_channel_offset(self, offset: int) -> None:
        """Scroll the visible window. Cheap: no reallocation, nothing lost.

        Every channel is already buffered, so this only changes which slice is
        drawn. The graphic keeps its shape -- ``n_visible`` rows either way --
        so there is no version bump and no rebuild; the next frame simply
        redraws every column from the new window.
        """
        with self._lock:
            offset = max(0, min(offset, self.n_channels - self.n_visible))
            if offset != self.channel_offset:
                self.channel_offset = offset
                self._mark_all_dirty()

    def set_n_visible(self, n: int) -> None:
        """Change how many channels are drawn, keeping their history.

        The stored data is untouched -- only the height of the window over it
        changes. The multiline graphic does change shape, so the version is
        bumped to have it rebuilt, but that is a GPU-side rebuild rather than a
        data reset: the traces reappear already populated.
        """
        with self._lock:
            n = max(1, min(n, self.n_channels))
            if n != self.n_visible:
                self.n_visible = n
                self.channel_offset = min(self.channel_offset, self.n_channels - self.n_visible)
                self._ch_mid = np.zeros((self.n_visible, 1), dtype=np.float32)
                self._mark_all_dirty()
                self._version += 1

    def set_display_dur(self, dur: float) -> None:
        with self._lock:
            dur = max(0.1, dur)
            if dur != self.display_dur:
                self._resize_display_dur(dur)

    def set_srate(self, srate: float) -> None:
        with self._lock:
            if srate != self.srate:
                self.srate = srate
                self._allocate()

    def set_envelope(self, envelope: bool) -> None:
        """Switch between raw and pre-reduced (min, max) input.

        Reallocates, since the raw buffer changes rank -- so whatever is
        currently displayed is discarded. Only worth calling when the source
        itself changed shape.
        """
        with self._lock:
            if bool(envelope) != self.envelope:
                self.envelope = bool(envelope)
                self._allocate()

    # ------------------------------------------------------------------
    # Properties and MultiLine data (called from render/UI thread)
    # ------------------------------------------------------------------

    @property
    def version(self) -> int:
        return self._version

    def _mark_all_dirty(self) -> None:
        """Force a full redraw on the next frame. Call while holding ``_lock``."""
        self._dirty_start = 0
        self._dirty_end = self.n_columns - 1

    def _visible(self) -> slice:
        """The channel slice currently on screen.

        Storage spans every channel; this is the window drawn from it.
        Normalization and midpoints use it too, so the amplitude scale follows
        what the user can see rather than channels off-screen.
        """
        return slice(self.channel_offset, self.channel_offset + self.n_visible)

    def _compute_y_scale(self) -> float:
        """Compute normalization scale from current buffer data.

        Fits the largest swing of any visible channel around its own centre
        to ±0.5, matching MultiLine z_offset_scale separation.
        Must be called while holding ``_lock``.
        """
        vis = self._visible()
        # The swing around each channel's own centre, whether or not rows are
        # centred: autoscale fits the signal, and a DC offset stays visible as
        # an offset instead of shrinking every trace to make room for it.
        mid = self._median_mid()
        mins = self.display_mins[:, vis] - mid
        maxs = self.display_maxs[:, vis] - mid
        max_abs = max(float(np.abs(mins).max()), float(np.abs(maxs).max()))
        if not max_abs > 0:
            return self._y_scale  # flat (or empty): nothing to fit, keep the scale
        return 0.5 / max_abs

    def _median_mid(self) -> np.ndarray:
        """Per-channel centre of the visible window, in data units.

        The median of the column midpoints, not the midpoint of the extremes:
        one spike would otherwise set the centre, and as spikes enter and
        leave the window every row would jump at each wrap.
        Must be called while holding ``_lock``.
        """
        vis = self._visible()
        return np.median((self.display_mins[:, vis] + self.display_maxs[:, vis]) / 2, axis=0)

    def _compute_ch_mid(self, scale: float) -> np.ndarray:
        """Per-row offset (post-scale) subtracted before amplitude scaling.

        The row's centre when ``center_rows`` is on, else zero so a real DC
        offset is drawn where it is. Must be called while holding ``_lock``.
        """
        if not self._center_rows:
            return np.zeros((self.n_visible, 1), dtype=np.float32)
        return (self._median_mid() * scale).astype(np.float32).reshape(-1, 1)

    def _build_multiline_array(self, mins, maxs, col_indices, scale) -> np.ndarray:
        """Build a ``[n_visible, 2*n_cols, 3]`` array from min/max slices.

        Must be called while holding ``_lock``.
        """
        vis = self._visible()
        mins = mins[:, vis]
        maxs = maxs[:, vis]
        n_cols = mins.shape[0]
        out = np.zeros((self.n_visible, 2 * n_cols, 3), dtype=np.float32)
        col_x = col_indices.astype(np.float32) / max(self.n_columns - 1, 1) * self.display_dur
        out[:, 0::2, 0] = col_x[np.newaxis, :]
        out[:, 1::2, 0] = col_x[np.newaxis, :]
        # ``amplitude_scale`` lets the user scale the waveform alone — the
        # channel row positions (Z below) are unaffected, so big-amplitude
        # signals just clip into adjacent rows rather than rescaling the
        # whole canvas. ``ch_mid`` is zero unless ``center_rows`` is on, so a
        # DC offset is either drawn at its true size or centred out -- never
        # added back after the zoom: that left mid * (1 - amp) in pre-zoom
        # units, many rows under a fixed range with a small ``amp``, and it
        # jumped at every wrap.
        amp = self._amplitude_scale
        ch_mid = self._ch_mid  # (n_visible, 1), already in post-_y_scale units
        out[:, 0::2, 1] = (mins.T * scale - ch_mid) * amp
        out[:, 1::2, 1] = (maxs.T * scale - ch_mid) * amp
        if self.channel_order == "top_down":
            # Channel 0 at the highest Z (drawn at the top of the canvas);
            # subsequent channels grow downward.
            z_indices = (self.n_visible - 1) - np.arange(self.n_visible)
        else:
            z_indices = np.arange(self.n_visible)
        out[:, :, 2] = z_indices[:, np.newaxis]
        return out

    # ------------------------------------------------------------------
    # Display-state setters (thread-safe, mark dirty)
    # ------------------------------------------------------------------

    @property
    def amplitude_scale(self) -> float:
        return self._amplitude_scale

    def set_amplitude_scale(self, scale: float) -> None:
        scale = max(float(scale), 1e-6)
        with self._lock:
            if scale == self._amplitude_scale:
                return
            self._amplitude_scale = scale
            self._mark_all_dirty()

    @property
    def autoscale(self) -> bool:
        return self._autoscale

    def set_autoscale(self, enabled: bool) -> None:
        """Refit the scale to the data (True) or hold it where it is (False).

        Re-enabling refits immediately rather than waiting for the next sweep,
        and resets ``amplitude_scale`` to 1 so the range shown is the fit.
        """
        with self._lock:
            self._autoscale = bool(enabled)
            if self._autoscale:
                self._amplitude_scale = 1.0
                self._y_scale = self._compute_y_scale()
                self._ch_mid = self._compute_ch_mid(self._y_scale)
                self._mark_all_dirty()

    @property
    def y_range(self) -> float:
        """Data value drawn at a row's half-band edge: each row spans ``±y_range``."""
        return 0.5 / (self._y_scale * self._amplitude_scale)

    def set_y_range(self, half_range: float) -> None:
        """Fix each row to ``±half_range`` data units. Turns autoscale off.

        Resets ``amplitude_scale`` to 1: the range shown is the product of the
        two, so after the user types one it alone should define the scale --
        a leftover factor would resurface as flat traces under autoscale.
        """
        half_range = float(half_range)
        if not np.isfinite(half_range) or half_range <= 0:
            raise ValueError(f"y range must be a positive number, got {half_range!r}")
        with self._lock:
            self._autoscale = False
            self._amplitude_scale = 1.0
            self._y_scale = 0.5 / half_range
            self._ch_mid = self._compute_ch_mid(self._y_scale)
            self._mark_all_dirty()

    @property
    def center_rows(self) -> bool:
        return self._center_rows

    def set_center_rows(self, enabled: bool) -> None:
        """Centre each row on its own signal (True) or show real DC offsets (False)."""
        with self._lock:
            if bool(enabled) == self._center_rows:
                return
            self._center_rows = bool(enabled)
            self._ch_mid = self._compute_ch_mid(self._y_scale)
            self._mark_all_dirty()

    def set_channel_order(self, order: str) -> None:
        if order not in ("top_down", "bottom_up"):
            raise ValueError(f"channel_order must be 'top_down' or 'bottom_up', got {order!r}")
        with self._lock:
            if order == self.channel_order:
                return
            self.channel_order = order
            self._mark_all_dirty()

    def get_multiline_data(self) -> np.ndarray:
        """Full data shaped ``[n_visible, 2*n_columns, 3]`` for fastplotlib MultiLineGraphic.

        Y-coordinates are normalized so the max absolute value maps to ±0.5,
        and Z-coordinates encode channel index for z_offset_scale separation.
        """
        with self._lock:
            if self._autoscale:
                self._y_scale = self._compute_y_scale()
            self._ch_mid = self._compute_ch_mid(self._y_scale)
            out = self._build_multiline_array(
                self.display_mins,
                self.display_maxs,
                np.arange(self.n_columns),
                self._y_scale,
            )
            self._dirty_start = None
            self._dirty_end = None
            return out

    def get_dirty_multiline_range(self) -> tuple[np.ndarray, int, int] | None:
        """Incremental update for dirty column range.

        Returns ``(data_slice, col_start, n_cols)`` or ``None`` if clean.
        If the scale changed significantly, returns a full-buffer update.
        """
        with self._lock:
            if self._dirty_start is None:
                return None

            # Autoscale refits once per sweep, at the wrap, so a sweep is drawn
            # at one scale. Only the first sweep, still filling from nothing,
            # also refits as it goes once the scale has drifted far. Counted
            # in samples rather than read off the dirty range, which cannot
            # tell a wrap from a push that happens to fill the whole ring.
            old_scale = self._y_scale
            sweep = self._samples_since_alloc // self.total_raw_samples
            refit = False
            if self._autoscale:
                new_scale = self._compute_y_scale()
                drifted = old_scale > 0 and abs(new_scale - old_scale) / old_scale > 0.2
                refit = sweep != self._fit_sweep or (sweep == 0 and drifted)
            if refit:
                self._fit_sweep = sweep
                self._y_scale = new_scale
                self._ch_mid = self._compute_ch_mid(self._y_scale)
                out = self._build_multiline_array(
                    self.display_mins,
                    self.display_maxs,
                    np.arange(self.n_columns),
                    self._y_scale,
                )
                self._dirty_start = None
                self._dirty_end = None
                return out, 0, self.n_columns

            start = self._dirty_start
            end = self._dirty_end
            self._dirty_start = None
            self._dirty_end = None

            if end >= start:
                n_cols = end - start + 1
                out = self._build_multiline_array(
                    self.display_mins[start : end + 1],
                    self.display_maxs[start : end + 1],
                    np.arange(start, end + 1),
                    old_scale,
                )
                return out, start, n_cols
            else:
                # Wrapped — full update
                self._ch_mid = self._compute_ch_mid(self._y_scale)
                out = self._build_multiline_array(
                    self.display_mins,
                    self.display_maxs,
                    np.arange(self.n_columns),
                    self._y_scale,
                )
                return out, 0, self.n_columns

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _col_for_pos(self, pos: int) -> int:
        col = int(pos * self.n_columns / self.total_raw_samples)
        return min(col, self.n_columns - 1)

    def _recompute_columns(self, first_col: int, n_cols: int) -> None:
        for i in range(n_cols):
            col = (first_col + i) % self.n_columns
            start = int(col * self.samples_per_column)
            end = int((col + 1) * self.samples_per_column)
            end = min(end, self.total_raw_samples)
            if start < end:
                chunk = self.raw_buffer[start:end]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    if self.envelope:
                        # Min over the lower bounds, max over the upper ones --
                        # the same envelope this column would have had from raw
                        # samples, provided the upstream buckets are finer.
                        mins = np.nanmin(chunk[..., 0], axis=0)
                        maxs = np.nanmax(chunk[..., 1], axis=0)
                    else:
                        mins = np.nanmin(chunk, axis=0)
                        maxs = np.nanmax(chunk, axis=0)
                # Replace NaN results (all-NaN columns) with 0
                self.display_mins[col] = np.nan_to_num(mins, nan=0.0)
                self.display_maxs[col] = np.nan_to_num(maxs, nan=0.0)

    def _mark_dirty(self, first_col: int, last_col: int) -> None:
        if first_col <= last_col:
            if self._dirty_start is None:
                self._dirty_start = first_col
                self._dirty_end = last_col
            elif self._dirty_start <= self._dirty_end:
                self._dirty_start = min(self._dirty_start, first_col)
                self._dirty_end = max(self._dirty_end, last_col)
            else:
                self._dirty_start = 0
                self._dirty_end = self.n_columns - 1
        else:
            # Wrapping range
            if self._dirty_start is None:
                self._dirty_start = first_col
                self._dirty_end = last_col
            else:
                self._dirty_start = 0
                self._dirty_end = self.n_columns - 1

    def _resize_display_dur(self, new_dur: float) -> None:
        """Resize buffer for new display duration, preserving data and write position.

        Instead of resetting ``write_pos`` to 0, the sweep cursor stays at the
        same time-offset and existing samples are remapped by age into the new
        buffer.  Must be called while holding ``_lock``.
        """
        old_total = self.total_raw_samples
        old_write_pos = self.write_pos
        old_raw = self.raw_buffer
        old_times = self._times

        self.display_dur = new_dur
        new_total = max(int(round(self.srate * new_dur)), 1)
        new_n_columns = min(self._configured_n_columns, new_total)

        if new_total == old_total:
            # Raw buffer unchanged; just update x-axis metadata
            self.n_columns = new_n_columns
            self.samples_per_column = new_total / new_n_columns
            self.sweep_col = self._col_for_pos(self.write_pos)
            self._events_dirty = True
            self._version += 1
            return

        # New write position: same total-sample count, different modulus
        new_write_pos = self._samples_since_alloc % new_total

        # Create new (zeroed) buffer. Shape derived from the existing one so it
        # keeps both the full channel width and, in envelope mode, the trailing
        # (min, max) pair -- writing n_visible here silently mis-sized it.
        new_raw = np.zeros((new_total,) + self.raw_buffer.shape[1:], dtype=np.float32)
        new_times = np.full(new_total, np.nan)

        # Copy data preserving sample ages
        available = min(self._samples_since_alloc, old_total)
        keep = min(available, new_total)

        if keep > 0:
            # Extract `keep` most recent samples from old buffer (oldest first)
            old_start = (old_write_pos - keep) % old_total
            new_start = (new_write_pos - keep) % new_total
            # The sample times ride along at the same ring positions.
            for old, new in ((old_raw, new_raw), (old_times, new_times)):
                if old_start + keep <= old_total:
                    old_data = old[old_start : old_start + keep]
                else:
                    first = old_total - old_start
                    old_data = np.concatenate([old[old_start:], old[: keep - first]])

                # Insert into new buffer ending at new_write_pos - 1
                if new_start + keep <= new_total:
                    new[new_start : new_start + keep] = old_data
                else:
                    first = new_total - new_start
                    new[new_start:] = old_data[:first]
                    new[: keep - first] = old_data[first:]

        # Update state
        self.total_raw_samples = new_total
        self.n_columns = new_n_columns
        self.samples_per_column = new_total / new_n_columns
        self.raw_buffer = new_raw
        self._times = new_times
        self.write_pos = new_write_pos
        self.sweep_col = self._col_for_pos(new_write_pos)

        # Recompute display columns from new raw data
        self.display_mins = np.zeros((new_n_columns, self.n_channels), dtype=np.float32)
        self.display_maxs = np.zeros((new_n_columns, self.n_channels), dtype=np.float32)
        self._recompute_columns(0, new_n_columns)

        self._dirty_start = None
        self._dirty_end = None
        self._events_dirty = True
        self._version += 1

    # ------------------------------------------------------------------
    # Time and events
    # ------------------------------------------------------------------

    @property
    def elapsed_time(self) -> float:
        """Current elapsed time in seconds (thread-safe)."""
        with self._lock:
            return self._elapsed

    def push_events(self, events: list[SweepEvent]) -> None:
        """Add events to the store. Thread-safe.

        An event already stored is skipped, so a replay that passes the same
        events again (an NWB seek back) does not draw each one twice.
        """
        with self._lock:
            stored = [ev for ev, _ in self._events]
            for ev in events:
                if ev not in stored:
                    stored.append(ev)
                    self._events.append([ev, -1])
            # Their samples may already be here: match against what the ring
            # holds since the last time jump, oldest first.
            n = min(self._samples_since_alloc - self._continuous_index, self.total_raw_samples)
            if n > 0:
                pos = (self.write_pos - n + np.arange(n)) % self.total_raw_samples
                times = self._times[pos]
                self._pin_events(times, self._samples_since_alloc - n, float(times[0]) - 0.5 / self.srate)
            self._events_dirty = True

    def _unpin_events(self) -> None:
        for item in self._events:
            item[1] = -1

    def _pin_events(self, times: np.ndarray, base: int, after: float) -> None:
        """Match waiting events to the nearest sample of ``times`` (ascending;
        ``times[0]`` is sample ``base``). An event later than the last sample
        keeps waiting; one at or before ``after`` is not for these samples.
        Must be called while holding ``_lock``."""
        latest = float(times[-1]) + 0.5 / self.srate
        for item in self._events:
            t = item[0].t_elapsed
            if item[1] < 0 and after < t <= latest:
                i = min(int(np.searchsorted(times, t)), len(times) - 1)
                if i > 0 and t - times[i - 1] <= times[i] - t:
                    i -= 1
                item[1] = base + i

    def clear_events(self) -> None:
        """Drop every stored event. Thread-safe."""
        with self._lock:
            self._events.clear()
            self._events_dirty = True

    def get_visible_events(self) -> list[tuple[SweepEvent, float]]:
        """Return visible events with their x-positions. Thread-safe.

        Returns list of ``(event, x_position)`` for events whose sample is
        still in the ring. An event is matched once to the sample nearest its
        time, among those since the last time jump (see
        :data:`~phosphor.constants.TIME_JUMP_TOLERANCE`), and drawn at that
        sample from then on: it stays on its data even when the timestamps
        do not advance at exactly ``srate`` (a source whose true rate differs,
        or one that drops samples).
        Events later than the newest sample wait in the store until the data
        catches up, so events may arrive before or after their samples.
        """
        with self._lock:
            total = self.total_raw_samples
            oldest = self._samples_since_alloc - total
            result = []
            # Iterate newest-first so the render pool (which has a fixed
            # capacity) keeps the most recent events when there are more
            # visible events than pool slots.
            for ev, index in reversed(self._events):
                if index >= max(oldest, 0):
                    result.append((ev, (index % total) / self.srate))
            self._events_dirty = False
            return result
