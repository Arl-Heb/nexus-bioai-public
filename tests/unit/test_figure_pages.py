"""The interactive figures as a page needs them: safe to embed, readable without a browser."""

import json
from typing import Any

import pytest

from apps.dashboard.figures import (
    DrawnFigure,
    as_csv,
    columns_of,
    drawn,
    drawn_for,
    embeddable,
    figure_named,
    values_of,
)
from nexus.figures import Figure

SPEC: dict[str, Any] = {
    "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
    "title": {"text": "A curve", "subtitle": ["AUROC 0.900 over 40 samples."]},
    "data": {"values": [{"x": 0.0, "y": 1.0}, {"x": 0.5, "y": 2.0, "Label": "a,b"}]},
    "mark": "line",
}


def figure(spec: dict[str, Any] = SPEC) -> Figure:
    return Figure(key="curve", title="A curve", spec=spec, note="Drag to zoom.")


def test_the_numbers_behind_a_figure_are_its_own_data() -> None:
    data: Any = SPEC["data"]
    assert values_of(SPEC) == data["values"]
    assert values_of({"mark": "line"}) == []
    assert values_of({"data": {"url": "somewhere.csv"}}) == []


def test_every_column_any_row_names_is_a_column() -> None:
    assert columns_of(values_of(SPEC)) == ("x", "y", "Label")


def test_a_missing_value_is_an_empty_cell_and_a_comma_is_quoted() -> None:
    lines = as_csv(SPEC).splitlines()
    assert lines[0] == "x,y,Label"
    assert lines[1] == "0.0,1.0,"
    assert lines[2] == '0.5,2.0,"a,b"'


def test_the_file_keeps_the_digits_the_table_rounds() -> None:
    spec = {"data": {"values": [{"v": 0.123456789}]}}
    assert as_csv(spec).splitlines()[1] == "0.123456789"
    assert drawn(figure(spec)).rows == [["0.1235"]]


def test_a_closing_tag_cannot_end_the_script_element_early() -> None:
    spec = {"data": {"values": [{"name": "</script><script>alert(1)</script>"}]}}
    text = embeddable(spec)
    assert "</script>" not in text
    assert json.loads(text)["data"]["values"][0]["name"] == "</script><script>alert(1)</script>"


def test_a_comment_opener_cannot_hide_the_rest_of_the_page() -> None:
    assert "<!--" not in embeddable({"data": {"values": [{"name": "<!-- x"}]}})


def test_the_page_writes_the_title_so_the_drawing_does_not_repeat_it() -> None:
    item = drawn(figure())
    assert item.title == "A curve"
    assert item.method == "AUROC 0.900 over 40 samples."
    assert "title" not in json.loads(item.spec)


def test_a_figure_with_no_title_keeps_its_specification() -> None:
    item = drawn(figure({"data": {"values": [{"x": 1}]}, "mark": "point"}))
    assert item.method == ""
    assert json.loads(item.spec)["mark"] == "point"


def test_the_table_under_a_figure_is_capped_and_says_how_many_are_left() -> None:
    values = [{"x": index} for index in range(500)]
    item = drawn(figure({"data": {"values": values}}))
    assert len(item.rows) == 200
    assert item.total_rows == 500
    assert item.hidden_rows == 300


def test_a_short_figure_hides_nothing() -> None:
    assert drawn(figure()).hidden_rows == 0


def test_an_empty_figure_list_is_a_real_answer() -> None:
    assert drawn_for("biomarker_discovery", {}) == []


def test_a_figure_is_found_by_its_key_and_missing_keys_are_none() -> None:
    result = {
        "primary_model": "logistic_regression",
        "models": [{"name": "logistic_regression", "held_out": {}, "features": []}],
        "differential": {
            "false_discovery_rate": 0.05,
            "tested_features": 2,
            "significant_features": 1,
            "positive_units": 2,
            "negative_units": 2,
            "method": "Welch's t-test with Benjamini-Hochberg correction.",
            "features": [
                {"feature_id": "A", "log2_fold_change": 1.0, "q_value": 0.01},
                {"feature_id": "B", "log2_fold_change": -1.0, "q_value": 0.5},
            ],
        },
    }
    found = drawn_for("biomarker_discovery", result)
    assert found, "a result with differential features should draw a volcano"
    assert figure_named("biomarker_discovery", result, found[0].key) is not None
    assert figure_named("biomarker_discovery", result, "not-a-figure") is None


@pytest.mark.parametrize("value", [True, False, None, 1.23456789, "text"])
def test_every_kind_of_value_becomes_a_cell(value: object) -> None:
    item = DrawnFigure(key="k", title="t", note="", method="", spec="{}")
    assert item.hidden_rows == 0
    assert as_csv({"data": {"values": [{"v": value}]}}).splitlines()[0] == "v"
