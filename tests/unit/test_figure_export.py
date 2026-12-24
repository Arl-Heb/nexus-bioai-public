"""Taking a figure out of the application: as a picture, as rows, or as the specification."""

import csv
import io
import json
from typing import Any

import pytest

from nexus.figures import FORMATS, MEDIA_TYPES, figure_bytes, renderer_available
from nexus.figures.export import RendererMissingError, rows_of, to_csv, to_png, to_svg

pytest.importorskip("vl_convert")

SIMPLE: dict[str, Any] = {
    "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
    "title": "A line",
    "width": 300,
    "height": 200,
    "data": {"values": [{"x": 0, "y": 0.0}, {"x": 1, "y": 1.5}, {"x": 2, "y": 0.5}]},
    "mark": {"type": "line"},
    "encoding": {
        "x": {"field": "x", "type": "quantitative", "title": "x"},
        "y": {"field": "y", "type": "quantitative", "title": "y"},
    },
}

LAYERED: dict[str, Any] = {
    "$schema": SIMPLE["$schema"],
    "title": "A line and the limit beside it",
    "width": 300,
    "height": 200,
    "layer": [
        dict(SIMPLE, title=None),
        {
            "data": {"values": [{"at": 1.0}]},
            "mark": {"type": "rule"},
            "encoding": {"y": {"field": "at", "type": "quantitative"}},
        },
    ],
}


def test_the_specification_leaves_as_formatted_json() -> None:
    content = figure_bytes(SIMPLE, "vl.json")
    assert json.loads(content) == SIMPLE
    assert b"\n" in content, "a specification a reader may open is indented"


def test_the_rows_behind_a_simple_figure_are_the_rows_it_draws() -> None:
    assert rows_of(SIMPLE) == SIMPLE["data"]["values"]
    table = list(csv.DictReader(io.StringIO(to_csv(SIMPLE).decode())))
    assert [row["x"] for row in table] == ["0", "1", "2"]
    assert "layer" not in table[0], "one dataset needs no layer column"


def test_a_layered_figure_says_which_layer_each_row_came_from() -> None:
    rows = rows_of(LAYERED)
    assert [row["layer"] for row in rows] == ["line", "line", "line", "rule"]
    assert rows[-1]["at"] == 1.0
    columns = csv.DictReader(io.StringIO(to_csv(LAYERED).decode())).fieldnames
    assert columns == ["layer", "x", "y", "at"], "every column of every layer, first seen first"


def test_a_layer_without_its_own_data_inherits_the_figure_s() -> None:
    inheriting = {
        "data": {"values": [{"x": 1, "y": 2}]},
        "layer": [{"mark": "point"}, {"mark": "line"}],
    }
    assert rows_of(inheriting) == [
        {"layer": "point", "x": 1, "y": 2},
        {"layer": "line", "x": 1, "y": 2},
    ]


def test_a_figure_with_no_data_exports_an_empty_table() -> None:
    assert to_csv({"mark": "point"}) == b""


def test_the_svg_is_text_that_holds_the_title() -> None:
    content = to_svg(SIMPLE).decode()
    assert content.startswith("<svg")
    assert "A line" in content, "the title stays text, so it can be searched and restyled"
    assert "</svg>" in content


def test_the_png_is_a_png_drawn_above_its_nominal_size() -> None:
    content = to_png(SIMPLE)
    assert content[:8] == b"\x89PNG\r\n\x1a\n"
    width = int.from_bytes(content[16:20], "big")
    assert width > SIMPLE["width"], "a picture for a reader is drawn above one pixel per point"
    assert len(to_png(SIMPLE, scale=1.0)) < len(content)


def test_every_named_format_has_a_media_type_and_produces_bytes() -> None:
    for shape in FORMATS:
        assert MEDIA_TYPES[shape]
        assert figure_bytes(SIMPLE, shape)


def test_an_unknown_format_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="pdf"):
        figure_bytes(SIMPLE, "pdf")


def test_the_drawing_library_is_reported_as_present_here() -> None:
    assert renderer_available(), "the dev environment installs the figures extra"


def test_without_the_drawing_library_the_error_says_what_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nexus.figures.export.renderer_available", lambda: False)
    with pytest.raises(RendererMissingError, match="vl-convert-python"):
        to_svg(SIMPLE)
    with pytest.raises(RendererMissingError, match=r"vl\.json or csv"):
        to_png(SIMPLE)
    # The forms that need nothing still work.
    assert figure_bytes(SIMPLE, "csv")
    assert figure_bytes(SIMPLE, "vl.json")


def test_the_report_section_names_every_figure_and_where_to_get_it() -> None:
    from nexus.figures import figures_for, figures_section

    result = {
        "primary_model": "logistic_regression",
        "models": [
            {
                "name": "logistic_regression",
                "features": [],
                "held_out": {
                    "threshold": 0.5,
                    "sample_count": 30,
                    "auroc": 0.9,
                    "roc_curve": [
                        {"false_positive_rate": 0.0, "recall": 0.0, "threshold": 1.0},
                        {"false_positive_rate": 1.0, "recall": 1.0, "threshold": 0.0},
                    ],
                },
            }
        ],
        "differential": {"features": []},
    }
    figures = figures_for("biomarker_discovery", result)
    assert figures, "the fixture is meant to produce at least one figure"
    lines = figures_section("biomarker_discovery", result, "a-run-id")
    text = "\n".join(lines)
    assert lines[0] == "## Figures"
    for figure in figures:
        assert f"/api/v1/runs/a-run-id/figures/{figure.key}." in text
    for form in FORMATS:
        assert form in text
    assert figures_section("biomarker_discovery", {}, "a-run-id") == []


def test_a_figure_says_in_words_what_it_shows() -> None:
    from nexus.figures.specs import roc_curve

    metrics = {
        "threshold": 0.4,
        "sample_count": 40,
        "auroc": 0.87,
        "distinct_thresholds": 40,
        "roc_curve": [
            {"false_positive_rate": rate, "recall": recall, "threshold": threshold}
            for rate, recall, threshold in [
                (0.0, 0.0, 0.95),
                (0.1, 0.6, 0.6),
                (0.3, 0.9, 0.4),
                (1.0, 1.0, 0.05),
            ]
        ],
    }
    figure = roc_curve(metrics, "random_forest")
    assert figure is not None
    said = figure.description
    assert said.startswith("ROC curve: random_forest.")
    assert "AUROC 0.870 over 40 samples" in said, "the method travels with the words"
    # Measured off the specification, so it cannot disagree with the picture: the chance line
    # and the operating point are layers of their own and are not counted as data.
    assert "The figure draws 4 points." in said
    assert "X (False positive rate) runs 0 to 1." in said
    assert "Y (Recall) runs 0 to 1." in said
    assert said.endswith(figure.note), "the caveat is part of what a reader is told"
    # Vega-Lite puts this on the drawn figure as its accessible name.
    assert figure.spec["description"] == said
    drawn = to_svg(figure.spec).decode()
    assert f"<desc>{said}</desc>" in drawn, "a saved SVG opened alone still says what it shows"
    assert "<title>ROC curve: random_forest</title>" in drawn


def test_a_figure_whose_axes_do_not_move_says_only_how_much_it_draws() -> None:
    from nexus.figures.specs import Figure

    flat = Figure(
        key="flat",
        title="One value",
        spec={
            "data": {"values": [{"x": 1, "y": 2}]},
            "mark": "point",
            "encoding": {"x": {"field": "x"}, "y": {"field": "y"}},
        },
    )
    assert flat.description == "One value. The figure draws 1 point."
