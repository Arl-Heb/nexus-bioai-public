"""The chart builders: every figure must carry its numbers and nothing from a dataset as markup."""

import re

import pytest

from apps.dashboard import charts
from apps.dashboard.charts import SCATTER_SLOTS, SERIES_SLOTS


def test_a_bar_chart_carries_the_same_numbers_as_a_table() -> None:
    chart = charts.bar_chart("Scores", [("logistic_regression", 0.92), ("random_forest", 0.85)])
    assert chart.rows == [["logistic_regression", "0.920"], ["random_forest", "0.850"]]
    assert "logistic_regression" in chart.svg
    assert chart.svg.startswith("<svg")


def test_a_reference_line_is_dashed_and_named() -> None:
    chart = charts.bar_chart("Scores", [("model", 0.9)], reference=("chance", 0.5))
    assert 'class="reference"' in chart.svg
    assert ["chance (reference)", "0.500"] in [list(row) for row in chart.rows]


def test_a_name_from_a_dataset_cannot_inject_markup() -> None:
    """Identifiers reach a chart from an uploaded file, so they are escaped like report text."""
    chart = charts.bar_chart("Scores", [('<script>alert("x")</script>', 1.0)])
    assert "<script>" not in chart.svg
    assert "&lt;script&gt;" in chart.svg


def test_a_diverging_chart_says_the_direction_in_words() -> None:
    chart = charts.diverging_bar_chart(
        "Taxa",
        [("OTU1", 2.1), ("OTU2", -1.4)],
        positive_label="higher in cases",
        negative_label="higher in controls",
    )
    assert [row[2] for row in chart.rows] == ["higher in cases", "higher in controls"]
    assert "--diverging-high" in chart.svg
    assert "--diverging-low" in chart.svg


def test_a_scatter_never_puts_more_than_three_colours_on_one_surface() -> None:
    """Every pair of colours is on screen at once, and only three slots clear every pair."""
    groups = [(f"group {index}", [(float(index), float(index))]) for index in range(6)]
    chart = charts.scatter_chart("Points", groups, x_label="x", y_label="y")
    assert len(chart.legend) == SCATTER_SLOTS
    used = {int(match) for match in re.findall(r"--series-(\d)", chart.svg)}
    assert used <= {1, 2, 3}


def test_every_series_in_a_scatter_has_its_own_marker_shape() -> None:
    groups = [("a", [(0.0, 0.0)]), ("b", [(1.0, 1.0)])]
    chart = charts.scatter_chart("Points", groups, x_label="x", y_label="y")
    assert [shape for _, _, shape in chart.legend] == ["circle", "square"]
    assert "<circle" in chart.svg
    assert "<rect" in chart.svg


def test_colour_slots_are_never_cycled_past_the_eighth() -> None:
    for slot in range(SERIES_SLOTS * 2):
        chart = charts.bar_chart("Scores", [("a", 1.0)], slot=slot)
        used = {int(match) for match in re.findall(r"--series-(\d)", chart.svg)}
        assert used <= set(range(1, SERIES_SLOTS + 1))


@pytest.mark.parametrize(
    "chart",
    [
        charts.bar_chart("Empty", []),
        charts.column_chart("Empty", []),
        charts.scatter_chart("Empty", [], x_label="x", y_label="y"),
        charts.line_chart("Empty", [], x_label="x", y_label="y"),
        charts.histogram("Empty", []),
        charts.diverging_bar_chart("Empty", []),
    ],
)
def test_no_data_renders_a_figure_that_says_so(chart: charts.Chart) -> None:
    assert "No data" in chart.svg
    assert chart.rows == ()


def test_a_histogram_bins_in_python_and_reports_every_bin() -> None:
    chart = charts.histogram("Weights", [float(value) for value in range(100)], bins=10)
    assert len(chart.rows) == 10
    assert sum(int(row[1].replace(",", "")) for row in chart.rows) == 100


def test_one_value_does_not_break_a_histogram() -> None:
    chart = charts.histogram("Weights", [3.0, 3.0, 3.0], bins=5)
    assert sum(int(row[1]) for row in chart.rows) == 3


def test_a_meter_shows_a_share_and_stays_inside_the_track() -> None:
    assert "100.0%" in charts.meter("Storage", 2.5, "over the ceiling").svg
    assert "0.0%" in charts.meter("Storage", -1.0, "nothing used").svg


def test_a_bar_is_rounded_at_the_data_end_only() -> None:
    svg = charts.bar_chart("Scores", [("model", 1.0)]).svg
    # One arc at each corner of the data end, and none at the baseline.
    assert svg.count(" 0 0 1 ") == 2


def test_a_column_chart_keeps_marks_within_the_thickness_limit() -> None:
    svg = charts.column_chart("Per day", [(str(day), 1.0) for day in range(3)]).svg
    widths = [float(match) for match in re.findall(r"h(\d+\.\d)", svg)]
    assert widths
    assert max(widths) <= 24.0


def test_a_calibration_line_can_carry_its_perfect_diagonal() -> None:
    chart = charts.line_chart(
        "Calibration",
        [("model", [(0.1, 0.0), (0.9, 1.0)])],
        x_label="predicted",
        y_label="observed",
        diagonal=True,
    )
    assert "perfect" in chart.svg
    assert len(chart.rows) == 2


def test_an_infinite_value_is_reported_as_unavailable() -> None:
    chart = charts.bar_chart("Scores", [("model", float("inf"))])
    assert chart.rows[0][1] == "n/a"
