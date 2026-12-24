"""Get Vega-Lite figures ready for a page: the spec, a table and a CSV, all from the same rows."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from nexus.figures import Figure, figures_for

# A table under a figure is there to be read, not to be scrolled for a minute. The file holds
# every row; this is what the page shows before it says how many are left.
TABLE_ROWS = 200


@dataclass(frozen=True)
class DrawnFigure:
    key: str
    title: str
    note: str
    method: str
    spec: str
    columns: tuple[str, ...] = ()
    rows: list[list[str]] = field(default_factory=list)
    total_rows: int = 0

    @property
    def hidden_rows(self) -> int:
        return max(0, self.total_rows - len(self.rows))


def values_of(spec: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    data = spec.get("data")
    if not isinstance(data, Mapping):
        return []
    values = data.get("values")
    if not isinstance(values, Sequence) or isinstance(values, str):
        return []
    return [row for row in values if isinstance(row, Mapping)]


def columns_of(values: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """In the order they first appear."""
    columns: list[str] = []
    for row in values:
        for name in row:
            if name not in columns:
                columns.append(str(name))
    return tuple(columns)


def _cell(value: object) -> str:
    """Shortened, for the table."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:,.4g}"
    return str(value)


def _exact(value: object) -> str:
    """Every digit, for the CSV."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def as_csv(spec: Mapping[str, Any]) -> str:
    values = values_of(spec)
    columns = columns_of(values)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    for row in values:
        writer.writerow([_exact(row.get(name)) for name in columns])
    return out.getvalue()


def embeddable(spec: Mapping[str, Any]) -> str:
    """JSON that's safe inside a <script>. Escapes anything that could close the tag."""
    text = json.dumps(spec, allow_nan=False, default=str)
    return text.replace("</", "<\\/").replace("<!--", "<\\!--")


def _without_title(spec: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """The page already prints the title."""
    copy = dict(spec)
    title = copy.pop("title", None)
    if isinstance(title, Mapping):
        subtitle = title.get("subtitle")
        if isinstance(subtitle, str):
            return copy, subtitle
        if isinstance(subtitle, Sequence):
            return copy, " ".join(str(line) for line in subtitle)
    return copy, ""


def drawn(figure: Figure) -> DrawnFigure:
    values = values_of(figure.spec)
    columns = columns_of(values)
    spec, method = _without_title(figure.spec)
    return DrawnFigure(
        key=figure.key,
        title=figure.title,
        note=figure.note,
        method=method,
        spec=embeddable(spec),
        columns=columns,
        rows=[[_cell(row.get(name)) for name in columns] for row in values[:TABLE_ROWS]],
        total_rows=len(values),
    )


def drawn_for(kind: str, result: Mapping[str, Any]) -> list[DrawnFigure]:
    return [drawn(figure) for figure in figures_for(kind, result)]


def figure_named(kind: str, result: Mapping[str, Any], key: str) -> Figure | None:
    for figure in figures_for(kind, result):
        if figure.key == key:
            return figure
    return None
