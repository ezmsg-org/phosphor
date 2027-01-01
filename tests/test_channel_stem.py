"""The per-channel stem plot: heights, colours, axis range, histogram, zoom, hover."""

import numpy as np
import pytest
from PySide6 import QtCore, QtGui


@pytest.fixture
def make_stem(qapp):
    from phosphor.channel_stem import ChannelStemWidget

    widgets = []

    def make(n=4, **kwargs):
        widget = ChannelStemWidget([f"ch {i}" for i in range(n)], **kwargs)
        widget.resize(400, 200)
        widgets.append(widget)
        return widget

    yield make
    for widget in widgets:
        widget.deleteLater()


def test_each_stem_stands_from_zero_to_its_value_in_its_colour(make_stem):
    stem = make_stem()
    stem.push_data(np.array([10.0, 5.0, np.nan, 0.0]))
    stem.set_colors(np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]], dtype=float))
    image = stem.grab().toImage()
    ratio = image.devicePixelRatio()

    def seen(channel, value):
        """Which of red, green and blue stand out within a pixel of that height."""
        y = int(stem._y(value, stem._top()) * ratio)
        columns = range(int((stem._x(channel) - 2) * ratio), int((stem._x(channel) + 2) * ratio) + 1)
        pixels = [image.pixelColor(x, y).getRgbF()[:3] for x in columns]
        return tuple(np.max(pixels, axis=0) > 0.45)

    assert seen(0, 9.0) == seen(0, 1.5) == (True, False, False)
    assert seen(1, 1.5) == (False, True, False)
    assert seen(1, 7.0) == (False, False, False)  # above its head
    assert seen(2, 1.5) == (False, False, False)  # no value, no stem


def test_the_axis_makes_room_for_a_near_reference_line_only(make_stem):
    stem = make_stem()
    stem.push_data(np.array([1.0, 2.0, 3.0, 10.0]))
    assert stem._top() == pytest.approx(10.5)
    stem.set_reference_lines([15.0])
    assert stem._top() == pytest.approx(15.75)
    stem.set_reference_lines([1000.0])
    assert stem._top() == pytest.approx(10.5)


@pytest.mark.parametrize("values", [[np.nan] * 4, [0.0] * 4, [-1.0] * 4, [1e-7] * 4, [1e7] * 4])
def test_any_range_paints(make_stem, values):
    stem = make_stem()
    stem.push_data(np.array(values))
    assert not stem.grab().isNull()


def test_hover_finds_the_channel_and_names_it(make_stem):
    stem = make_stem(value_unit="µV")
    stem.push_data(np.array([1.0, 2.0, np.nan, 4.0]))
    stem.set_annotations(["", "high", "", ""])
    stem.grab()
    assert [stem._channel_at(stem._x(i)) for i in range(4)] == [0, 1, 2, 3]
    assert stem._channel_at(0.0) == -1 and stem._channel_at(399.0) == -1
    assert [stem._tooltip_text(i) for i in range(3)] == ["ch 0: 1.0 µV", "ch 1: 2.0 µV (high)", "ch 2: n/a"]


def test_wrong_sized_updates_are_ignored_and_no_channels_paints(make_stem):
    stem = make_stem()
    stem.push_data(np.arange(4.0))
    stem.push_data(np.arange(3.0))
    stem.set_colors(np.ones((3, 4)))
    assert np.array_equal(stem._values, np.arange(4.0)) and stem._colors is None
    empty = make_stem(0)
    assert not empty.grab().isNull() and empty._channel_at(10.0) == -1


def test_the_histogram_counts_channels_on_the_stems_axis(make_stem):
    stem = make_stem(6, value_unit="µV")
    stem.push_data(np.array([10.0, 10.0, 10.0, 2.0, np.nan, -1.0]))
    image = stem.grab().toImage()
    counts, edges = stem._histogram(stem._top())
    assert counts.sum() == 5 and counts[0] == 1  # the negative one counts at zero
    area, ratio = stem._histogram_area, image.devicePixelRatio()
    assert area.left() > stem._plot.right() and (area.top(), area.bottom()) == (stem._plot.top(), stem._plot.bottom())

    def reach(value):
        """How far right the bar at that value is painted, as a share of the area."""
        i = np.searchsorted(edges, value, side="right") - 1
        y = int(stem._y((edges[i] + edges[i + 1]) / 2, stem._top()) * ratio)
        columns = np.arange(int(area.left() * ratio) + 2, int(area.right() * ratio))
        painted = [image.pixelColor(int(x), y).redF() > 0.35 for x in columns]
        return np.mean(painted)

    assert reach(10.0) == pytest.approx(3 / 5, abs=0.05)
    assert reach(2.0) == pytest.approx(1 / 5, abs=0.05)
    assert reach(6.0) == 0
    assert stem._bar_text(stem._y(10.0, stem._top())).startswith("3 channels, ")


def _scroll(stem, steps):
    at = QtCore.QPointF(50, 50)
    stem.wheelEvent(
        QtGui.QWheelEvent(
            at,
            at,
            QtCore.QPoint(),
            QtCore.QPoint(0, 120 * steps),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.ScrollPhase.NoScrollPhase,
            False,
        )
    )


def test_scrolling_lowers_the_top_of_both_plots_and_back(make_stem):
    stem = make_stem()
    stem.push_data(np.array([1.0, 2.0, 3.0, 500.0]))
    fitted = stem._top()
    _scroll(stem, 20)
    assert stem._top() < 50
    assert not stem.grab().isNull() and stem._histogram(stem._top())[0].sum() == 3
    _scroll(stem, -100)
    assert stem._top() == fitted and stem._zoomed_top is None
    _scroll(stem, 5)
    stem.clear_values()
    assert stem._zoomed_top is None
