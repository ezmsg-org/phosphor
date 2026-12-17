"""Tests for SpectrogramBuffer, SpectrogramWidget (linear + log freq), and ChannelPlotControlsWidget."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtCore, QtGui

from phosphor.controls import ChannelPlotControlsWidget
from phosphor.spectrogram_buffer import SpectrogramBuffer
from phosphor.spectrogram_widget import SpectrogramConfig, SpectrogramWidget


def test_spectrogram_buffer_sweeps_and_cycles_channels():
    buf = SpectrogramBuffer(n_channels=16, n_bins=33, step_rate=10.0, display_dur=2.0)
    assert buf.single_channel is True
    assert buf.n_visible == 1
    assert buf.n_columns == 20

    # Push 3 frames: channel 0 = -20 dB, channel 1 = -60 dB
    frame = np.zeros((33, 16), dtype=np.float32)
    frame[:, 0] = -20.0
    frame[:, 1] = -60.0
    buf.push_data(np.stack([frame, frame, frame], axis=0))
    assert buf.write_col == 3
    assert np.allclose(buf.history[0], -20.0)

    # Switching channel clears history and resets sweep to column 0
    buf.set_channel_offset(1)
    assert buf.channel_offset == 1
    assert buf.write_col == 0
    assert np.all(np.isnan(buf.history))

    buf.push_data(frame)
    assert np.allclose(buf.history[0], -60.0)


def test_spectrogram_buffer_color_scale_and_display_dur():
    buf = SpectrogramBuffer(n_channels=4, n_bins=16, step_rate=4.0, display_dur=5.0)
    f = np.linspace(-80.0, -20.0, 16, dtype=np.float32)[:, None]
    buf.push_data(np.repeat(f, 4, axis=1))
    assert buf.vmin == pytest.approx(-80.0)
    assert buf.vmax == pytest.approx(-20.0)

    buf.set_color_range(-70.0, -10.0)
    assert not buf.autoscale
    assert buf.color_range == (-70.0, -10.0)

    buf.scale_color_range(2.0)  # halve span around midpoint (-40): [-55, -25]
    assert buf.vmin == pytest.approx(-55.0)
    assert buf.vmax == pytest.approx(-25.0)

    buf.set_autoscale(True)
    assert buf.autoscale
    assert buf.vmin == pytest.approx(-80.0)
    assert buf.vmax == pytest.approx(-20.0)

    buf.set_display_dur(10.0)
    assert buf.display_dur == pytest.approx(10.0)
    assert buf.n_columns == 40


def test_spectrogram_widget_renders_linear_and_log_and_cycles_channels(qapp):
    cfg = SpectrogramConfig(
        n_channels=12,
        srate=1000.0,
        n_bins=257,
        step_rate=10.0,
        display_dur=4.0,
        channel_labels=[f"A-{i + 1}" for i in range(12)],
        value_unit="dB",
    )
    widget = SpectrogramWidget(cfg)
    widget.resize(640, 360)

    # Push a tone at ~60 Hz
    freqs = np.linspace(0.0, 500.0, 257, dtype=np.float32)
    spec = np.full((257, 12), -80.0, dtype=np.float32)
    spec[np.argmin(np.abs(freqs - 60.0)), :] = -10.0
    widget.push_data(spec)

    # Render in linear frequency mode
    pix_lin = widget.grab()
    assert not pix_lin.isNull()
    assert not widget.log_freq

    # Toggle log frequency mode via API and keyboard 'L'
    widget.set_log_freq(True)
    assert widget.log_freq
    pix_log = widget.grab()
    assert not pix_log.isNull()

    # Cycle channel with keyboard Down / PageDown
    ev_down = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Down, QtCore.Qt.KeyboardModifier.NoModifier
    )
    widget.keyPressEvent(ev_down)
    assert widget.spectrogram_buffer.channel_offset == 1
    assert "A-2" in widget._range_label.text()

    ev_pgdn = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_PageDown, QtCore.Qt.KeyboardModifier.NoModifier
    )
    widget.keyPressEvent(ev_pgdn)
    assert widget.spectrogram_buffer.channel_offset == 9

    # Controls bar works identically without a Visible spinbox, and drives Channel, Freq, Log f, Scale
    controls = ChannelPlotControlsWidget(widget)
    assert controls._spin_visible is None
    assert controls._btn_log_freq is not None
    assert controls._btn_log_freq.isChecked() is True
    assert controls._edit_vmin is not None and controls._edit_vmax is not None

    controls._on_ch_up()
    assert widget.spectrogram_buffer.channel_offset == 8

    controls._btn_log_freq.setChecked(False)
    assert widget.log_freq is False

    controls._edit_vmin.setText("-90")
    controls._edit_vmin.setModified(True)
    controls._edit_vmax.setText("0")
    controls._edit_vmax.setModified(True)
    controls._on_color_range_committed()
    assert widget.spectrogram_buffer.color_range == (-90.0, 0.0)
    assert not widget.spectrogram_buffer.autoscale
