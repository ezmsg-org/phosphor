"""The controls bar's amplitude range field, autoscale and center toggles.

A stub stands in for the plot: the bar only touches the buffer and a few plot
methods, and a real SweepWidget needs a GPU.
"""

import numpy as np
import pytest

from phosphor.sweep_buffer import SweepBuffer


class StubPlot:
    channel_labels_visible = False

    def __init__(self):
        self._buffer = SweepBuffer(n_channels=4, srate=1000.0, display_dur=1.0, n_columns=10, n_visible=4)
        x = np.ones((500, 4), dtype=np.float32)
        x[::2] = -1.0  # a ±1 swing: autoscale shows a range of 1
        self._buffer.push_data(x)
        self._buffer.get_multiline_data()

    def set_channel_labels_visible(self, visible):
        pass

    def _zoom_amplitude(self, factor):
        self._buffer.set_amplitude_scale(self._buffer.amplitude_scale * factor)

    def _update_range_label(self):
        pass


@pytest.fixture
def controls(qapp):
    from phosphor.controls import ChannelPlotControlsWidget

    return ChannelPlotControlsWidget(StubPlot())


def test_the_field_shows_the_range_and_typing_fixes_it(controls):
    buf = controls._plot._buffer
    controls._sync_from_buffer()
    assert controls._edit_range.text() == "1"

    controls._edit_range.setText("250")
    controls._edit_range.setModified(True)  # as typing would
    controls._on_range_committed()

    assert buf.y_range == pytest.approx(250.0)
    assert not buf.autoscale
    assert not controls._btn_auto.isChecked()


def test_leaving_an_untouched_field_keeps_autoscale_on(controls):
    """editingFinished fires on focus-out too."""
    controls._sync_from_buffer()
    controls._on_range_committed()
    assert controls._plot._buffer.autoscale


def test_the_tooltips_name_the_shortcuts(controls):
    for widget in (controls._edit_range, controls._btn_auto):
        tip = widget.toolTip()
        assert "- shrink" in tip and "= grow" in tip and "A toggle autoscale" in tip


def test_the_center_button_follows_and_drives_the_buffer(controls):
    buf = controls._plot._buffer
    assert not controls._btn_center.isChecked()  # real DC by default
    controls._btn_center.setChecked(True)
    assert buf.center_rows
    buf.set_center_rows(False)
    controls._sync_from_buffer()
    assert not controls._btn_center.isChecked()


def test_the_range_buttons_fix_the_range_and_auto_returns_to_the_fit(controls):
    buf = controls._plot._buffer
    controls._scale_range(0.5)
    assert not buf.autoscale
    assert buf.y_range == pytest.approx(0.5)
    controls._scale_range(2.0)
    assert buf.y_range == pytest.approx(1.0)
    assert buf.amplitude_scale == 1.0
    buf.set_amplitude_scale(3.0)  # e.g. restored from an older settings file
    controls._btn_auto.setChecked(True)
    assert buf.autoscale
    assert buf.amplitude_scale == 1.0
    assert buf.y_range == pytest.approx(1.0)


def test_keyboard_and_scroll_zoom_fix_the_range_too():
    """-/= and Shift+scroll go through _zoom_amplitude; on a range buffer they
    must act like /2 and x2, not leave a factor hidden behind the readout."""
    from phosphor.channel_plot import ChannelPlotWidget

    plot = StubPlot()
    buf = plot._buffer
    ChannelPlotWidget._zoom_amplitude(plot, 2.0)  # zoom in: half the range
    assert not buf.autoscale
    assert buf.y_range == pytest.approx(0.5)
    assert buf.amplitude_scale == 1.0


def test_shift_scroll_up_zooms_in():
    """rendercanvas reports scrolling up (away from the user) as negative dy."""
    from types import SimpleNamespace

    from phosphor.channel_plot import ChannelPlotWidget

    plot = StubPlot()
    plot._zoom_amplitude = lambda factor: ChannelPlotWidget._zoom_amplitude(plot, factor)
    plot._shift_wheel_delta = ChannelPlotWidget._shift_wheel_delta
    ChannelPlotWidget._on_wheel_event(plot, SimpleNamespace(dy=-120.0, dx=0.0, modifiers=("Shift",)))
    assert plot._buffer.y_range < 1.0  # smaller range: a bigger signal
