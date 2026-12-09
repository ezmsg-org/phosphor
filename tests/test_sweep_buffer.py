"""SweepBuffer's CPU-side reduction, including the envelope input mode.

``SweepBuffer`` is pure numpy and threading -- no canvas, no GPU -- so it can be
exercised headlessly, which is where the reduction logic actually lives.

The property that matters for envelope mode is *equivalence*: pushing a
pre-reduced (min, max) stream must draw what the raw signal would have drawn.
If that does not hold, moving decimation upstream changes what the user sees,
and the whole point was that it should not.
"""

import numpy as np
import pytest

from phosphor.sweep_buffer import SweepBuffer


def swing(n_samples: int, n_channels: int, amplitude: float = 1.0, dc: float = 0.0) -> np.ndarray:
    """Alternating ±amplitude about *dc*: autoscale fits the swing, not the offset."""
    x = np.full((n_samples, n_channels), amplitude, dtype=np.float32)
    x[::2] *= -1
    return x + np.float32(dc)


def make_buffer(**kwargs) -> SweepBuffer:
    defaults = dict(n_channels=4, srate=1000.0, display_dur=1.0, n_columns=10, n_visible=4)
    defaults.update(kwargs)
    return SweepBuffer(**defaults)


def minmax_decimate(raw: np.ndarray, factor: int) -> np.ndarray:
    """(n, ch) -> (n // factor, ch, 2), the shape an upstream decimator emits."""
    n = raw.shape[0] // factor * factor
    buckets = raw[:n].reshape(-1, factor, raw.shape[1])
    return np.stack([buckets.min(axis=1), buckets.max(axis=1)], axis=-1)


# ---- raw mode is unchanged --------------------------------------------------


def test_raw_push_reduces_to_columns():
    buf = make_buffer()
    raw = np.zeros((1000, 4), dtype=np.float32)
    raw[15, 0] = 5.0  # column 0 spans samples 0..99
    raw[150, 1] = -3.0  # column 1 spans 100..199
    buf.push_data(raw)

    assert buf.display_maxs[0, 0] == pytest.approx(5.0)
    assert buf.display_mins[1, 1] == pytest.approx(-3.0)


def test_raw_push_still_accepts_1d():
    buf = make_buffer(n_channels=1, n_visible=1)
    buf.push_data(np.ones(1000, dtype=np.float32))
    assert buf.display_maxs.max() == pytest.approx(1.0)


# ---- envelope mode ----------------------------------------------------------


def test_envelope_matches_raw_for_the_same_signal():
    """The equivalence that justifies decimating upstream at all.

    Note the envelope buffer is configured at the *envelope* rate, not the raw
    one: ``srate`` describes the stream being pushed. Both buffers then span the
    same wall-clock second over the same ten columns, so each column covers the
    same 100 raw samples, and the two reductions must agree exactly.
    """
    rng = np.random.default_rng(0)
    raw = rng.standard_normal((1000, 4)).astype(np.float32)
    factor = 10

    from_raw = make_buffer(srate=1000.0)
    from_raw.push_data(raw)

    from_env = make_buffer(srate=1000.0 / factor, envelope=True)
    from_env.push_data(minmax_decimate(raw, factor))

    np.testing.assert_allclose(from_env.display_mins, from_raw.display_mins)
    np.testing.assert_allclose(from_env.display_maxs, from_raw.display_maxs)


def test_envelope_srate_is_the_bucket_rate():
    """Sizing from the pre-decimation rate is the easy mistake: the ring would
    be `factor` times too long and the sweep would sit mostly empty."""
    buf = make_buffer(srate=100.0, display_dur=1.0, envelope=True)
    assert buf.total_raw_samples == 100
    assert buf.raw_buffer.shape == (100, 4, 2)


def test_envelope_preserves_a_spike_stride_decimation_would_lose():
    """The motivating case, end to end through the buffer."""
    raw = np.zeros((1000, 1), dtype=np.float32)
    raw[37, 0] = 100.0  # missed by raw[::10]

    buf = make_buffer(n_channels=1, n_visible=1, envelope=True)
    buf.push_data(minmax_decimate(raw, 10))

    assert buf.display_maxs.max() == pytest.approx(100.0)


def test_envelope_allocates_a_rank_3_raw_buffer():
    assert make_buffer(envelope=True).raw_buffer.shape == (1000, 4, 2)
    assert make_buffer().raw_buffer.shape == (1000, 4)


def test_envelope_rejects_raw_shaped_data():
    """A silent misread here would plot half the channels at wrong values."""
    buf = make_buffer(envelope=True)
    with pytest.raises(ValueError, match="expects .*n_channels, 2"):
        buf.push_data(np.zeros((100, 4), dtype=np.float32))


def test_raw_mode_rejects_envelope_shaped_data():
    buf = make_buffer()
    with pytest.raises(ValueError, match="Did you mean envelope=True"):
        buf.push_data(np.zeros((100, 4, 2), dtype=np.float32))


def test_envelope_channel_padding_keeps_the_pair_axis():
    """Fewer channels than configured pads the channel axis only."""
    buf = make_buffer(n_channels=4, n_visible=4, envelope=True)
    data = np.ones((100, 2, 2), dtype=np.float32)
    buf.push_data(data)
    # Channels 0-1 carry the pushed value; 2-3 were padded with zeros.
    assert buf.display_maxs[0, 0] == pytest.approx(1.0)
    assert buf.display_maxs[0, 3] == pytest.approx(0.0)


def test_envelope_channel_trimming():
    buf = make_buffer(n_channels=2, n_visible=2, envelope=True)
    buf.push_data(np.ones((100, 5, 2), dtype=np.float32))
    assert buf.display_maxs.shape[1] == 2


def test_envelope_wraps_the_ring_like_raw():
    """More samples than one sweep must wrap, not overflow."""
    buf = make_buffer(envelope=True)
    env = np.zeros((1500, 4, 2), dtype=np.float32)
    env[..., 1] = 2.0
    buf.push_data(env)  # 1.5x the 1000-sample ring
    assert buf.display_maxs.max() == pytest.approx(2.0)


def test_set_envelope_reallocates():
    buf = make_buffer()
    assert buf.raw_buffer.ndim == 2
    buf.set_envelope(True)
    assert buf.raw_buffer.ndim == 3
    assert buf.envelope
    # Idempotent: no reallocation, and the version does not churn.
    version = buf.version
    buf.set_envelope(True)
    assert buf.version == version


def test_envelope_scale_and_midpoint_use_both_bounds():
    """_compute_y_scale/_compute_ch_mid read display_mins/maxs, so an envelope
    must fill both -- a bug filling only one would autoscale to half range."""
    buf = make_buffer(n_channels=1, n_visible=1, envelope=True)
    env = np.zeros((100, 1, 2), dtype=np.float32)
    env[..., 0] = -4.0
    env[..., 1] = 4.0
    buf.push_data(env)

    assert buf.display_mins.min() == pytest.approx(-4.0)
    assert buf.display_maxs.max() == pytest.approx(4.0)
    # ±0.5 normalization over a ±4 range.
    assert buf._compute_y_scale() == pytest.approx(0.125)


def test_row_centre_ignores_sparse_spikes():
    """A spike must not set the row centre: when it did, zoomed rows jumped at
    every wrap as spikes entered and left the window."""
    buf = make_buffer(n_channels=2, n_visible=2, n_columns=100, srate=1000.0, center_rows=True)
    x = np.tile(np.array([[-1.0, 1.0]], dtype=np.float32), (1000, 1))  # fills the window
    x[::2] *= -1
    x[:, 1] += 3.0  # DC bias is still centred out
    x[100, :] -= 50.0  # one spike per channel
    buf.push_data(x)
    with buf._lock:
        mid = buf._compute_ch_mid(1.0).ravel()
    assert mid == pytest.approx([0.0, 3.0], abs=1e-6)


@pytest.mark.parametrize("center_rows, expected", [(False, 0.2), (True, 0.0)])
def test_row_offset_depends_only_on_the_range_shown(center_rows, expected):
    """The range readout is y_scale * amp combined, so a small amp under a
    fixed range looks identical to amp=1 -- and used to offset every row by
    mid * (1 - amp) in pre-zoom units, which jumped at each wrap. Now a DC
    offset is drawn at its true size against the range, or centred out."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 20, (1000, 4)).astype(np.float32) + np.float32(200.0)
    for amp in (1.0, 0.01):
        buf = make_buffer(n_columns=100, amplitude_scale=amp, autoscale=False, y_range=500.0, center_rows=center_rows)
        buf.push_data(x)
        rows = buf.get_multiline_data()[:, :, 1]
        # 200 of a ±500 range is 0.2 of a row (a row spans ±0.5).
        assert np.median(rows, axis=1) == pytest.approx([expected] * 4, abs=0.01)


def test_autoscale_fits_the_swing_not_the_offset_in_either_mode():
    """Center decides where a trace sits, never the range."""
    buf = make_buffer(n_channels=1, n_visible=1)
    buf.push_data(swing(1000, 1, amplitude=4.0, dc=1000.0))
    buf.get_multiline_data()
    assert buf.y_range == pytest.approx(4.0)
    buf.set_center_rows(True)
    assert buf.center_rows
    assert buf.y_range == pytest.approx(4.0)


def test_autoscale_refits_at_the_wrap_not_mid_sweep():
    buf = make_buffer(n_channels=1, n_visible=1)  # 1000-sample sweep
    buf.push_data(swing(1000, 1, amplitude=1.0))
    buf.get_dirty_multiline_range()
    assert buf.y_range == pytest.approx(1.0)
    buf.push_data(swing(300, 1, amplitude=10.0))  # mid-sweep: scale holds
    buf.get_dirty_multiline_range()
    assert buf.y_range == pytest.approx(1.0)
    buf.push_data(swing(800, 1, amplitude=10.0))  # crosses the wrap: refit
    buf.get_dirty_multiline_range()
    assert buf.y_range == pytest.approx(10.0)


def test_a_flat_signal_keeps_the_scale():
    buf = make_buffer(n_channels=1, n_visible=1)
    buf.push_data(swing(1000, 1, amplitude=2.0))
    buf.get_multiline_data()
    buf.push_data(np.full((1000, 1), 5.0, dtype=np.float32))
    buf.get_multiline_data()
    assert buf.y_range == pytest.approx(2.0)


def test_typing_a_range_resets_the_amplitude_factor():
    buf = make_buffer(amplitude_scale=0.01)
    buf.set_y_range(500.0)
    assert buf.amplitude_scale == 1.0
    assert buf.y_range == pytest.approx(500.0)
    buf.set_amplitude_scale(2.0)  # zoom still works relative to the typed range
    assert buf.y_range == pytest.approx(250.0)


# ---- scrolling keeps what it already drew ----------------------------------
#
# Scrolling by one channel used to reallocate every buffer, so 31 of 32 rows
# were thrown away and redrawn from nothing even though their data had not
# changed. The fix is that storage spans every channel and the visible window
# is a view over it.


def channel_ramp(n_samples: int, n_channels: int) -> np.ndarray:
    """Each channel holds its own index, so a row's identity is its value."""
    return np.tile(np.arange(n_channels, dtype=np.float32), (n_samples, 1))


def test_all_channels_are_buffered_not_just_the_visible_ones():
    buf = make_buffer(n_channels=64, n_visible=8)
    assert buf.raw_buffer.shape[1] == 64
    assert buf.display_mins.shape[1] == 64


def test_scrolling_does_not_reallocate_or_rebuild():
    """A rebuild is what blanks the plot; the graphic keeps its shape here."""
    buf = make_buffer(n_channels=64, n_visible=8)
    buf.push_data(channel_ramp(1000, 64))

    version, raw = buf.version, buf.raw_buffer
    buf.set_channel_offset(1)

    assert buf.version == version, "scrolling must not force a graphic rebuild"
    assert buf.raw_buffer is raw, "scrolling must not reallocate the ring"


def test_scrolled_rows_keep_their_data():
    """The 31-of-32 case: everything that was on screen stays on screen.

    Asserted on the reduced columns rather than the multiline's y values,
    because those are normalized to the visible window -- scrolling onto a
    larger channel legitimately rescales every row, which would swamp the
    thing being checked.
    """
    buf = make_buffer(n_channels=64, n_visible=8)
    buf.push_data(channel_ramp(1000, 64))

    before = buf.display_maxs.copy()
    buf.set_channel_offset(1)

    # Storage is untouched by scrolling; the window moved over it.
    np.testing.assert_array_equal(buf.display_maxs, before)
    # The seven rows that were already on screen are the same seven channels.
    np.testing.assert_allclose(buf.display_maxs[:, 1:8].max(axis=0), np.arange(1, 8))
    # And the newly exposed row carries real data, not zeros.
    assert buf.display_maxs[:, 8].max() == pytest.approx(8.0)
    assert buf.get_multiline_data().shape[0] == 8


def test_a_channel_scrolled_into_view_has_history_immediately():
    """The case no amount of copy-on-scroll could fix: the data has to have
    been kept while the channel was off screen."""
    buf = make_buffer(n_channels=64, n_visible=4)
    buf.push_data(channel_ramp(1000, 64))

    buf.set_channel_offset(60)  # jump well past anything ever displayed
    data = buf.get_multiline_data()

    assert data.shape[0] == 4
    # Channels 60..63 were never visible, yet their columns are populated.
    np.testing.assert_allclose(buf.display_maxs[:, 60:64].max(axis=0), [60.0, 61.0, 62.0, 63.0])


def test_changing_visible_count_keeps_history_too():
    """Paging with /2 and x2 has the same problem and the same fix."""
    buf = make_buffer(n_channels=64, n_visible=8)
    buf.push_data(channel_ramp(1000, 64))
    raw = buf.raw_buffer

    buf.set_n_visible(16)

    assert buf.raw_buffer is raw, "resizing the window must not reallocate"
    assert buf.get_multiline_data().shape[0] == 16
    np.testing.assert_allclose(buf.display_maxs[:, :16].max(axis=0), np.arange(16))


def test_normalization_follows_the_visible_window():
    """Amplitude scale must track what is on screen -- an off-screen channel
    ten times larger should not flatten everything the user is looking at."""
    buf = make_buffer(n_channels=8, n_visible=2)
    data = swing(1000, 8, amplitude=0.0)
    data[:, 0:2] = swing(1000, 2, amplitude=1.0)
    data[:, 7] = swing(1000, 1, amplitude=100.0)[:, 0]  # far off screen
    buf.push_data(data)

    buf.get_multiline_data()
    assert buf._compute_y_scale() == pytest.approx(0.5)  # keyed to the visible 1.0

    buf.set_channel_offset(6)  # now channel 7 is visible
    assert buf._compute_y_scale() == pytest.approx(0.005)


def test_time_zoom_preserves_the_envelope_pair_axis():
    """_resize_display_dur rebuilt the ring at the wrong rank in envelope mode,
    so zooming time with the envelope on mis-sized the buffer."""
    buf = make_buffer(n_channels=4, n_visible=4, envelope=True)
    env = np.zeros((1000, 4, 2), dtype=np.float32)
    env[..., 0], env[..., 1] = -3.0, 3.0
    buf.push_data(env)

    buf.set_display_dur(0.5)

    assert buf.raw_buffer.ndim == 3
    assert buf.raw_buffer.shape[1:] == (4, 2)
    assert buf.display_maxs.max() == pytest.approx(3.0)


# ---- fixed amplitude range --------------------------------------------------


def test_a_fixed_scale_does_not_refit_when_the_signal_grows():
    """With autoscale off the scale must stay where the user put it, through
    both the drift check and the full rebuild a sweep wrap triggers."""
    buf = make_buffer()
    buf.push_data(np.full((500, 4), 1.0, dtype=np.float32))
    buf.get_multiline_data()
    buf.set_y_range(2.0)
    assert not buf.autoscale

    buf.push_data(np.full((1000, 4), 50.0, dtype=np.float32))  # wraps, 50x larger
    buf.get_dirty_multiline_range()
    buf.get_multiline_data()
    assert buf.y_range == pytest.approx(2.0)


def test_autoscale_refits_and_y_range_includes_the_amplitude_zoom():
    buf = make_buffer()
    buf.push_data(swing(500, 4))
    buf.get_multiline_data()
    assert buf.y_range == pytest.approx(1.0)

    buf.set_amplitude_scale(2.0)
    assert buf.y_range == pytest.approx(0.5), "zooming in shows half the range per row"

    buf.set_y_range(10.0)  # a typed range replaces the zoom
    buf.set_autoscale(True)  # re-enabling refits immediately
    assert buf.y_range == pytest.approx(1.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_set_y_range_rejects_non_positive_values(bad):
    with pytest.raises(ValueError):
        make_buffer().set_y_range(bad)
    with pytest.raises(ValueError):
        make_buffer(autoscale=False, y_range=bad)


def test_initial_fixed_range_is_held_from_the_first_sweep():
    """A rebuilt plot restores the range it had, including the amplitude zoom."""
    buf = make_buffer(amplitude_scale=2.0, autoscale=False, y_range=3.0)
    assert not buf.autoscale
    assert buf.y_range == pytest.approx(3.0)
    buf.push_data(np.full((500, 4), 50.0, dtype=np.float32))
    buf.get_multiline_data()
    assert buf.y_range == pytest.approx(3.0)


def test_initial_y_range_is_only_a_start_when_autoscaling():
    buf = make_buffer(y_range=3.0)
    assert buf.autoscale
    buf.push_data(swing(500, 4))
    buf.get_multiline_data()
    assert buf.y_range == pytest.approx(1.0)


# ---- events: time -> x, and what may be drawn --------------------------------
#
# make_buffer() is 1000 Hz over 1 s, so the ring holds 1000 samples and a
# sample's x (seconds) is its ring position / 1000.

from phosphor.sweep_buffer import SweepEvent  # noqa: E402


def push_at(buf: SweepBuffer, t0: float, n: int) -> None:
    buf.push_data(np.zeros((n, 4), dtype=np.float32), timestamps=t0)


def visible_x(buf: SweepBuffer) -> dict[float, float]:
    return {ev.t_elapsed: x for ev, x in buf.get_visible_events()}


def test_an_event_lands_on_the_sample_with_its_time():
    buf = make_buffer()
    push_at(buf, 10.0, 500)
    buf.push_events([SweepEvent(10.2)])
    assert visible_x(buf) == {10.2: pytest.approx(0.2)}


def test_an_event_ahead_of_its_samples_waits_for_them():
    buf = make_buffer()
    push_at(buf, 10.0, 500)
    buf.push_events([SweepEvent(10.7)])
    assert visible_x(buf) == {}
    push_at(buf, 10.5, 500)
    assert visible_x(buf) == {10.7: pytest.approx(0.7)}


def test_events_wrap_with_the_sweep_and_age_out():
    buf = make_buffer()
    for t0 in (10.0, 10.5, 11.0):
        push_at(buf, t0, 500)
    buf.push_events([SweepEvent(10.4), SweepEvent(10.6), SweepEvent(11.2)])
    # 10.4 is older than the 1 s window; 10.6 sits after the cursor (x 0.5).
    assert visible_x(buf) == {10.6: pytest.approx(0.6), 11.2: pytest.approx(0.2)}


def test_timestamp_jitter_is_not_a_time_jump():
    buf = make_buffer()
    push_at(buf, 10.0, 500)
    push_at(buf, 10.501, 500)
    buf.push_events([SweepEvent(10.2)])
    assert set(visible_x(buf)) == {10.2}


def test_a_seek_back_hides_events_that_would_land_on_samples_from_before_it():
    buf = make_buffer()
    push_at(buf, 10.0, 1000)
    buf.push_events([SweepEvent(10.8)])
    push_at(buf, 5.0, 200)  # NWB scrubbed back to 5 s
    buf.push_events([SweepEvent(4.9), SweepEvent(5.1)])
    # 10.8 is in the future again; 4.9 is within the window, but the samples
    # 0.1-0.3 s behind the cursor are from before the seek.
    assert visible_x(buf) == {5.1: pytest.approx(0.1)}


def test_replayed_events_are_stored_once():
    buf = make_buffer()
    push_at(buf, 10.0, 500)
    buf.push_events([SweepEvent(10.2, label="tone")])
    buf.push_events([SweepEvent(10.2, label="tone"), SweepEvent(10.2, label="cue")])
    assert sorted(ev.label for ev, _ in buf.get_visible_events()) == ["cue", "tone"]


def test_clear_events():
    buf = make_buffer()
    push_at(buf, 10.0, 500)
    buf.push_events([SweepEvent(10.2)])
    buf.clear_events()
    assert buf.get_visible_events() == []


def test_a_chunk_longer_than_the_ring_still_dates_its_end():
    buf = make_buffer()
    push_at(buf, 0.0, 1500)
    assert buf.elapsed_time == pytest.approx(1.5)


# -- events stay on their sample ------------------------------------------------
#
# A line is matched to a sample once and drawn there. Placing it by how far its
# time is behind the newest timestamp instead moves it whenever timestamps do
# not advance by exactly n / srate per n samples.


def stream(buf: SweepBuffer, t0: float, n_chunks: int, period: float, gap: float = 0.0, n: int = 100) -> float:
    """Push chunks of per-sample times ``period`` apart, ``gap`` s lost between chunks."""
    for _ in range(n_chunks):
        buf.push_data(np.zeros((n, 4), dtype=np.float32), timestamps=t0 + np.arange(n) * period)
        t0 += n * period + gap
    return t0


@pytest.mark.parametrize(
    "period, gap",
    [(1 / 990, 0.0), (1 / 1010, 0.0), (1 / 1000, 0.005)],
    ids=["slow-source", "fast-source", "dropped-samples"],
)
def test_a_line_does_not_move_when_timestamps_do_not_follow_the_nominal_rate(period, gap):
    buf = make_buffer()
    t = stream(buf, 10.0, 3, period, gap)
    buf.push_events([SweepEvent(10.0 + 150 * period + gap)])  # sample 150
    seen = []
    for _ in range(6):
        seen.append(visible_x(buf))
        t = stream(buf, t, 1, period, gap)
    assert all(list(x.values()) == [pytest.approx(0.150)] for x in seen), seen


def test_an_event_ahead_of_a_slow_source_lands_on_its_sample():
    buf = make_buffer()
    period = 1 / 990
    t = stream(buf, 10.0, 2, period)
    buf.push_events([SweepEvent(10.0 + 450 * period)])
    assert visible_x(buf) == {}
    stream(buf, t, 4, period)
    assert list(visible_x(buf).values()) == [pytest.approx(0.450)]


def test_a_line_stays_on_its_sample_through_a_time_zoom():
    buf = make_buffer()
    stream(buf, 10.0, 6, 1 / 990)
    buf.push_events([SweepEvent(10.0 + 450 / 990)])
    buf.set_display_dur(0.5)  # ring of 500: sample 450 is still in it
    assert list(visible_x(buf).values()) == [pytest.approx(0.450)]
    buf.set_display_dur(0.1)  # ring of 100: samples 500-599 only
    assert visible_x(buf) == {}
