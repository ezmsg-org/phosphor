"""Tests for SpectrumBuffer: in-place updates, channel retention, scaling, and envelopes."""

from __future__ import annotations

import numpy as np
import pytest

from phosphor.spectrum_buffer import SpectrumBuffer


def test_push_data_does_not_bump_version_and_retains_all_channels():
    buf = SpectrumBuffer(n_channels=8, n_bins=32, n_visible=4)
    v0 = buf.version

    spec = np.arange(32 * 8, dtype=np.float32).reshape(32, 8)
    buf.push_data(spec)
    assert buf.version == v0  # in-place vertex update, no MultiLine rebuild

    # Scrolling channels retains already-pushed data without waiting for a new frame.
    buf.set_channel_offset(4)
    assert buf.version == v0
    dirty = buf.get_dirty_multiline_range(500.0)
    assert dirty is not None
    data_slice, start, n_bins = dirty
    assert start == 0 and n_bins == 32
    assert data_slice.shape == (4, 64, 3)


def test_center_rows_fits_negative_db_spectra():
    buf = SpectrumBuffer(n_channels=2, n_bins=16, n_visible=2, center_rows=True, autoscale=True)
    # Typical dB PSD spanning -80 to -40 dB (half-span = 20 dB)
    bins = np.linspace(-80.0, -40.0, 16, dtype=np.float32)[:, None]
    spec = np.repeat(bins, 2, axis=1)
    buf.push_data(spec)
    ml = buf.get_multiline_data(100.0)
    assert buf.y_range == pytest.approx(20.0, rel=1e-4)
    # Centered trace fills ±0.5 cleanly instead of living only below 0
    assert float(ml[:, :, 1].min()) == pytest.approx(-0.5, abs=1e-4)
    assert float(ml[:, :, 1].max()) == pytest.approx(0.5, abs=1e-4)


def test_fixed_y_range_and_envelope_push():
    buf = SpectrumBuffer(n_channels=2, n_bins=10, n_visible=2, center_rows=False)
    env = np.zeros((10, 2, 2), dtype=np.float32)
    env[:, :, 0] = -5.0
    env[:, :, 1] = 15.0
    buf.push_data(env)
    buf.set_y_range(20.0)
    assert not buf.autoscale
    assert buf.y_range == pytest.approx(20.0)
    ml = buf.get_multiline_data(100.0)
    assert float(ml[0, 0, 1]) == pytest.approx(-5.0 / 40.0, abs=1e-5)
    assert float(ml[0, 1, 1]) == pytest.approx(15.0 / 40.0, abs=1e-5)


def test_nonfinite_values_do_not_break_autoscale():
    buf = SpectrumBuffer(n_channels=2, n_bins=8, n_visible=2, center_rows=True)
    spec = np.full((8, 2), -50.0, dtype=np.float32)
    spec[0, 0] = -np.inf
    spec[3, 1] = np.nan
    spec[4, 0] = -10.0
    buf.push_data(spec)
    ml = buf.get_multiline_data(100.0)
    assert np.all(np.isfinite(ml))
    assert buf.y_range == pytest.approx(20.0, rel=1e-4)
