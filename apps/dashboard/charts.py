"""SVG charts in plain Python, no JavaScript.

Every chart also gets a table. Series differ by shape as well as colour, text never uses a series
colour, and scatters stop at three groups. Colours are CSS variables, so light and dark both work.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from html import escape
from math import isfinite, log10

# Slots are assigned in this order and never cycled: a ninth series becomes "other".
SERIES_SLOTS = 8
# A scatter puts every pair of colours on screen at once, which only the first three survive.
SCATTER_SLOTS = 3
_SHAPES = ("circle", "square", "triangle", "diamond")

_WIDTH = 760
_ROW = 30
_BAR = 18  # At most 24, so the band keeps air around it.
_GAP = 2  # Surface-coloured gap between touching marks.


@dataclass(frozen=True)
class Chart:
    title: str
    svg: str
    columns: Sequence[str] = ()
    rows: Sequence[Sequence[str]] = ()
    note: str = ""
    legend: Sequence[tuple[str, int, str]] = field(default_factory=list)
    """Name, colour slot and shape of each series, for charts with more than one."""


def _text(value: object) -> str:
    return escape(str(value), quote=True)


def _format(value: float, digits: int = 3) -> str:
    """Measurements keep their decimals, counts don't."""
    if not isfinite(value):
        return "n/a"
    if digits == 0 or (value == int(value) and abs(value) >= 1e4):
        return f"{int(value):,}"
    return f"{value:,.{digits}f}"


def _nice_ceiling(value: float) -> float:
    """Round up to a tidy axis maximum. Falls back to 1 if the value isn't finite."""
    if not isfinite(value) or value <= 0:
        return 1.0
    scale = float(10 ** int(log10(value)))
    for step in (1.0, 2.0, 2.5, 5.0, 10.0):
        if value <= step * scale:
            return step * scale
    return 10.0 * scale


def _axis_ticks(highest: float, count: int = 4) -> list[float]:
    top = _nice_ceiling(highest)
    return [top * index / count for index in range(count + 1)]


def _svg(height: int, body: Iterable[str]) -> str:
    return (
        f'<svg class="chart" viewBox="0 0 {_WIDTH} {height}" role="img" '
        f'preserveAspectRatio="xMinYMin meet">' + "".join(body) + "</svg>"
    )


def _label(x: float, y: float, text: str, *, anchor: str = "start", small: bool = False) -> str:
    cls = "tick" if small else "mark-label"
    return (
        f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{_text(text)}</text>'
    )


def _marker(x: float, y: float, slot: int, size: float = 5.0) -> str:
    """Shape and colour both say which series it is."""
    shape = _SHAPES[slot % len(_SHAPES)]
    fill = f'fill="var(--series-{slot % SERIES_SLOTS + 1})" class="marker"'
    if shape == "circle":
        return f'<circle {fill} cx="{x:.1f}" cy="{y:.1f}" r="{size:.1f}"/>'
    if shape == "square":
        side = size * 1.8
        return (
            f'<rect {fill} x="{x - side / 2:.1f}" y="{y - side / 2:.1f}" '
            f'width="{side:.1f}" height="{side:.1f}" rx="1"/>'
        )
    if shape == "triangle":
        points = (
            f"{x:.1f},{y - size:.1f} {x + size:.1f},{y + size:.1f} {x - size:.1f},{y + size:.1f}"
        )
        return f'<polygon {fill} points="{points}"/>'
    points = (
        f"{x:.1f},{y - size:.1f} {x + size:.1f},{y:.1f} "
        f"{x:.1f},{y + size:.1f} {x - size:.1f},{y:.1f}"
    )
    return f'<polygon {fill} points="{points}"/>'


def _rounded_bar(x: float, y: float, width: float, height: float, radius: float = 4.0) -> str:
    """Rounded at the value end only."""
    radius = max(0.0, min(radius, width, height / 2))
    if width <= 0:
        return ""
    return (
        f'<path d="M{x:.1f},{y:.1f} h{width - radius:.1f} a{radius:.1f},{radius:.1f} 0 0 1 '
        f"{radius:.1f},{radius:.1f} v{height - 2 * radius:.1f} a{radius:.1f},{radius:.1f} 0 0 1 "
        f'-{radius:.1f},{radius:.1f} h-{width - radius:.1f} z"/>'
    )


def _rounded_column(x: float, y: float, width: float, height: float, radius: float = 4.0) -> str:
    radius = max(0.0, min(radius, height, width / 2))
    if height <= 0:
        return ""
    return (
        f'<path d="M{x:.1f},{y + radius:.1f} a{radius:.1f},{radius:.1f} 0 0 1 '
        f"{radius:.1f},-{radius:.1f} h{width - 2 * radius:.1f} a{radius:.1f},{radius:.1f} 0 0 1 "
        f'{radius:.1f},{radius:.1f} v{height - radius:.1f} h-{width:.1f} z"/>'
    )


def bar_chart(
    title: str,
    items: Sequence[tuple[str, float]],
    *,
    unit: str = "",
    slot: int = 0,
    reference: tuple[str, float] | None = None,
    note: str = "",
    digits: int = 3,
    label_column: str = "Name",
    value_column: str = "Value",
) -> Chart:
    """Horizontal bars, with the value at the tip."""
    if not items:
        return empty_chart(title, note)
    label_width = 210
    chart_width = _WIDTH - label_width - 90
    highest = max(
        [abs(value) for _, value in items if isfinite(value)]
        + [abs(reference[1]) if reference and isfinite(reference[1]) else 0.0]
    )
    top = _nice_ceiling(highest)
    height = len(items) * _ROW + 46
    body = [
        f'<line class="axis" x1="{label_width}" y1="20" x2="{label_width}" y2="{height - 26}"/>'
    ]
    for index, tick in enumerate(_axis_ticks(top)):
        x = label_width + chart_width * tick / top
        if index:
            body.append(
                f'<line class="grid" x1="{x:.1f}" y1="20" x2="{x:.1f}" y2="{height - 26}"/>'
            )
        body.append(_label(x, height - 10, _format(tick, digits), anchor="middle", small=True))
    for index, (name, value) in enumerate(items):
        y = 20 + index * _ROW + (_ROW - _BAR) / 2
        width = chart_width * max(0.0, value if isfinite(value) else 0.0) / top
        body.append(_label(label_width - 10, y + _BAR - 4, name, anchor="end"))
        body.append(
            f'<g fill="var(--series-{slot % SERIES_SLOTS + 1})">'
            + _rounded_bar(label_width + _GAP / 2, y, width, _BAR)
            + "</g>"
        )
        body.append(
            _label(label_width + width + 8, y + _BAR - 4, f"{_format(value, digits)}{unit}")
        )
    if reference is not None:
        name, value = reference
        x = label_width + chart_width * max(0.0, value) / top
        body.append(
            f'<line class="reference" x1="{x:.1f}" y1="14" x2="{x:.1f}" y2="{height - 26}"/>'
        )
        body.append(_label(x + 4, 12, f"{name} {_format(value, digits)}", small=True))
    rows = [[name, f"{_format(value, digits)}{unit}"] for name, value in items]
    if reference is not None:
        rows.append([f"{reference[0]} (reference)", _format(reference[1], digits)])
    return Chart(title, _svg(height, body), (label_column, value_column), rows, note)


def diverging_bar_chart(
    title: str,
    items: Sequence[tuple[str, float]],
    *,
    note: str = "",
    digits: int = 2,
    label_column: str = "Name",
    value_column: str = "Value",
    positive_label: str = "higher",
    negative_label: str = "lower",
) -> Chart:
    """Bars either side of zero. The sign is in the label too, so colour isn't the only clue."""
    if not items:
        return empty_chart(title, note)
    label_width = 210
    chart_width = _WIDTH - label_width - 110
    middle = label_width + chart_width / 2
    top = _nice_ceiling(max((abs(value) for _, value in items if isfinite(value)), default=0.0))
    height = len(items) * _ROW + 46
    body = [f'<line class="axis" x1="{middle:.1f}" y1="20" x2="{middle:.1f}" y2="{height - 26}"/>']
    for tick in (-top, -top / 2, top / 2, top):
        x = middle + chart_width / 2 * tick / top
        body.append(f'<line class="grid" x1="{x:.1f}" y1="20" x2="{x:.1f}" y2="{height - 26}"/>')
        body.append(_label(x, height - 10, _format(tick, digits), anchor="middle", small=True))
    for index, (name, value) in enumerate(items):
        y = 20 + index * _ROW + (_ROW - _BAR) / 2
        width = chart_width / 2 * (abs(value) if isfinite(value) else 0.0) / top
        colour = "var(--diverging-high)" if value >= 0 else "var(--diverging-low)"
        body.append(_label(label_width - 10, y + _BAR - 4, name, anchor="end"))
        if value >= 0:
            bar = _rounded_bar(middle + _GAP / 2, y, width, _BAR)
        else:
            # Mirrored, so the rounded end is again the data end.
            bar = (
                f'<g transform="translate({2 * middle:.1f},0) scale(-1,1)">'
                + _rounded_bar(middle + _GAP / 2, y, width, _BAR)
                + "</g>"
            )
        body.append(f'<g fill="{colour}">{bar}</g>')
        anchor = "start" if value >= 0 else "end"
        offset = 8 if value >= 0 else -8
        body.append(
            _label(
                middle + (width + offset if value >= 0 else -width + offset),
                y + _BAR - 4,
                _format(value, digits),
                anchor=anchor,
            )
        )
    rows = [
        [name, _format(value, digits), positive_label if value >= 0 else negative_label]
        for name, value in items
    ]
    return Chart(title, _svg(height, body), (label_column, value_column, "Direction"), rows, note)


def column_chart(
    title: str,
    items: Sequence[tuple[str, float]],
    *,
    slot: int = 0,
    note: str = "",
    digits: int = 0,
    unit: str = "",
    reference: tuple[str, float] | None = None,
    label_column: str = "Name",
    value_column: str = "Value",
    label_every: int = 1,
) -> Chart:
    """Read values off the axis; they aren't printed."""
    if not items:
        return empty_chart(title, note)
    height = 260
    left, bottom = 64, height - 40
    chart_width = _WIDTH - left - 24
    band = chart_width / len(items)
    width = min(24.0, max(3.0, band - _GAP * 2))
    highest = max(
        [value for _, value in items if isfinite(value)]
        + [reference[1] if reference and isfinite(reference[1]) else 0.0]
    )
    top = _nice_ceiling(highest)
    body = [f'<line class="axis" x1="{left}" y1="{bottom}" x2="{_WIDTH - 24}" y2="{bottom}"/>']
    for tick in _axis_ticks(top):
        y = bottom - (bottom - 24) * tick / top
        body.append(
            f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{_WIDTH - 24}" y2="{y:.1f}"/>'
        )
        body.append(_label(left - 8, y + 4, _format(tick, digits), anchor="end", small=True))
    for index, (name, value) in enumerate(items):
        x = left + band * index + (band - width) / 2
        column_height = (bottom - 24) * max(0.0, value if isfinite(value) else 0.0) / top
        body.append(
            f'<g fill="var(--series-{slot % SERIES_SLOTS + 1})">'
            + _rounded_column(x, bottom - column_height, width, column_height)
            + "</g>"
        )
        if index % max(1, label_every) == 0:
            body.append(_label(x + width / 2, bottom + 18, name, anchor="middle", small=True))
    if reference is not None:
        y = bottom - (bottom - 24) * reference[1] / top
        body.append(
            f'<line class="reference" x1="{left}" y1="{y:.1f}" x2="{_WIDTH - 24}" y2="{y:.1f}"/>'
        )
        body.append(
            _label(
                _WIDTH - 26,
                y - 6,
                f"{reference[0]} {_format(reference[1], digits)}",
                anchor="end",
                small=True,
            )
        )
    rows = [[name, f"{_format(value, digits)}{unit}"] for name, value in items]
    if reference is not None:
        rows.append([f"{reference[0]} (reference)", _format(reference[1], digits)])
    return Chart(title, _svg(height, body), (label_column, value_column), rows, note)


def scatter_chart(
    title: str,
    groups: Sequence[tuple[str, Sequence[tuple[float, float]]]],
    *,
    x_label: str,
    y_label: str,
    note: str = "",
    digits: int = 2,
    vertical_reference: float | None = None,
    horizontal_reference: tuple[str, float] | None = None,
    point_labels: Sequence[str] = (),
) -> Chart:
    """Three groups at most. More than that and the colours get too close."""
    # A point that is not finite cannot be placed, so it is left out of the drawing; the table
    # under the figure still counts every group it came from.
    groups = [
        (name, [(x, y) for x, y in group if isfinite(x) and isfinite(y)])
        for name, group in list(groups)[:SCATTER_SLOTS]
    ]
    points = [point for _, group in groups for point in group]
    if not points:
        return empty_chart(title, note)
    height = 340
    left, bottom, right, topmost = 72, height - 44, _WIDTH - 24, 24
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    x_low, x_high = min(xs), max(xs)
    y_low, y_high = min(ys), max(ys)
    x_span = (x_high - x_low) or 1.0
    y_span = (y_high - y_low) or 1.0
    x_low, x_high = x_low - x_span * 0.05, x_high + x_span * 0.05
    y_low, y_high = y_low - y_span * 0.05, y_high + y_span * 0.05

    def place(x: float, y: float) -> tuple[float, float]:
        at_x = left + (right - left) * (x - x_low) / (x_high - x_low)
        at_y = bottom - (bottom - topmost) * (y - y_low) / (y_high - y_low)
        return at_x, at_y

    body = [
        f'<line class="axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>',
        f'<line class="axis" x1="{left}" y1="{topmost}" x2="{left}" y2="{bottom}"/>',
    ]
    for step in range(5):
        value = y_low + (y_high - y_low) * step / 4
        _, y = place(x_low, value)
        body.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>')
        body.append(_label(left - 8, y + 4, _format(value, digits), anchor="end", small=True))
        value = x_low + (x_high - x_low) * step / 4
        x, _ = place(value, y_low)
        body.append(_label(x, bottom + 18, _format(value, digits), anchor="middle", small=True))
    if vertical_reference is not None and x_low <= vertical_reference <= x_high:
        x, _ = place(vertical_reference, y_low)
        body.append(
            f'<line class="reference" x1="{x:.1f}" y1="{topmost}" x2="{x:.1f}" y2="{bottom}"/>'
        )
    if horizontal_reference is not None and y_low <= horizontal_reference[1] <= y_high:
        _, y = place(x_low, horizontal_reference[1])
        body.append(f'<line class="reference" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>')
        body.append(_label(right - 2, y - 6, horizontal_reference[0], anchor="end", small=True))
    for slot, (_, group) in enumerate(groups):
        for x, y in group:
            at_x, at_y = place(x, y)
            body.append(_marker(at_x, at_y, slot, 4.5))
    for index, label in enumerate(point_labels[: len(points)]):
        if label:
            at_x, at_y = place(*points[index])
            body.append(_label(at_x + 8, at_y + 4, label, small=True))
    body.append(_label(_WIDTH / 2, height - 6, x_label, anchor="middle", small=True))
    body.append(
        f'<text class="tick" transform="translate(16,{(bottom + topmost) / 2:.1f}) rotate(-90)" '
        f'text-anchor="middle">{_text(y_label)}</text>'
    )
    rows = [
        [
            name,
            str(len(group)),
            _format(sum(x for x, _ in group) / len(group), digits),
            _format(sum(y for _, y in group) / len(group), digits),
        ]
        for name, group in groups
        if group
    ]
    legend = [(name, slot, _SHAPES[slot % len(_SHAPES)]) for slot, (name, _) in enumerate(groups)]
    return Chart(
        title,
        _svg(height, body),
        ("Group", "Points", f"Mean {x_label}", f"Mean {y_label}"),
        rows,
        note,
        legend if len(groups) > 1 else [],
    )


def line_chart(
    title: str,
    series: Sequence[tuple[str, Sequence[tuple[float, float]]]],
    *,
    x_label: str,
    y_label: str,
    note: str = "",
    digits: int = 2,
    diagonal: bool = False,
) -> Chart:
    """For things like calibration curves."""
    series = [
        (name, [(x, y) for x, y in group if isfinite(x) and isfinite(y)]) for name, group in series
    ]
    points = [point for _, group in series for point in group]
    if not points:
        return empty_chart(title, note)
    height = 300
    left, bottom, right, topmost = 72, height - 44, _WIDTH - 120, 24
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    x_low, x_high = min([*xs, 0.0]), max([*xs, 1.0] if diagonal else xs)
    y_low, y_high = min([*ys, 0.0]), max([*ys, 1.0] if diagonal else ys)
    if x_high == x_low:
        x_high = x_low + 1
    if y_high == y_low:
        y_high = y_low + 1

    def place(x: float, y: float) -> tuple[float, float]:
        return (
            left + (right - left) * (x - x_low) / (x_high - x_low),
            bottom - (bottom - topmost) * (y - y_low) / (y_high - y_low),
        )

    body = [
        f'<line class="axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>',
        f'<line class="axis" x1="{left}" y1="{topmost}" x2="{left}" y2="{bottom}"/>',
    ]
    for step in range(5):
        value = y_low + (y_high - y_low) * step / 4
        _, y = place(x_low, value)
        body.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>')
        body.append(_label(left - 8, y + 4, _format(value, digits), anchor="end", small=True))
        value = x_low + (x_high - x_low) * step / 4
        x, _ = place(value, y_low)
        body.append(_label(x, bottom + 18, _format(value, digits), anchor="middle", small=True))
    if diagonal:
        start, finish = (
            place(max(x_low, y_low), max(x_low, y_low)),
            place(min(x_high, y_high), min(x_high, y_high)),
        )
        body.append(
            f'<line class="reference" x1="{start[0]:.1f}" y1="{start[1]:.1f}" '
            f'x2="{finish[0]:.1f}" y2="{finish[1]:.1f}"/>'
        )
        body.append(_label(finish[0] + 6, finish[1] + 4, "perfect", small=True))
    for slot, (name, group) in enumerate(series):
        ordered = sorted(group)
        path = " ".join(
            f"{'M' if index == 0 else 'L'}{place(*point)[0]:.1f},{place(*point)[1]:.1f}"
            for index, point in enumerate(ordered)
        )
        body.append(
            f'<path class="series-line" d="{path}" '
            f'stroke="var(--series-{slot % SERIES_SLOTS + 1})"/>'
        )
        if ordered:
            at_x, at_y = place(*ordered[-1])
            body.append(_marker(at_x, at_y, slot))
            body.append(_label(at_x + 10, at_y + 4, name, small=True))
    body.append(_label(_WIDTH / 2, height - 6, x_label, anchor="middle", small=True))
    body.append(
        f'<text class="tick" transform="translate(16,{(bottom + topmost) / 2:.1f}) rotate(-90)" '
        f'text-anchor="middle">{_text(y_label)}</text>'
    )
    rows = [
        [name, _format(x, digits), _format(y, digits)]
        for name, group in series
        for x, y in sorted(group)
    ]
    return Chart(title, _svg(height, body), ("Series", x_label, y_label), rows, note)


def histogram(
    title: str,
    values: Sequence[float],
    *,
    bins: int = 20,
    unit: str = "",
    note: str = "",
    digits: int = 1,
    slot: int = 0,
) -> Chart:
    """Binned here, not in the browser."""
    numbers = [value for value in values if isfinite(value)]
    if not numbers:
        return empty_chart(title, note)
    low, high = min(numbers), max(numbers)
    if high == low:
        high = low + 1
    width = (high - low) / bins
    counts = [0] * bins
    for value in numbers:
        counts[min(bins - 1, int((value - low) / width))] += 1
    items = [
        (f"{low + index * width:,.{digits}f}", float(count)) for index, count in enumerate(counts)
    ]
    chart = column_chart(
        title,
        items,
        slot=slot,
        note=note,
        label_column=f"From{(' ' + unit) if unit else ''}",
        value_column="Count",
        label_every=max(1, bins // 8),
    )
    return Chart(chart.title, chart.svg, chart.columns, chart.rows, chart.note)


def meter(title: str, fraction: float, caption: str, *, note: str = "") -> Chart:
    fraction = max(0.0, min(1.0, fraction))
    height = 72
    track = _WIDTH - 48
    body = [
        f'<rect class="meter-track" x="24" y="16" width="{track}" height="16" rx="8"/>',
        f'<rect class="meter-fill" x="24" y="16" '
        f'width="{track * fraction:.1f}" height="16" rx="8"/>',
        _label(24, 54, caption),
        _label(_WIDTH - 24, 54, f"{fraction:.1%}", anchor="end"),
    ]
    return Chart(
        title, _svg(height, body), ("Measure", "Share"), [[caption, f"{fraction:.1%}"]], note
    )


def empty_chart(title: str, note: str = "") -> Chart:
    body = [_label(_WIDTH / 2, 40, "No data for this figure", anchor="middle", small=True)]
    return Chart(title, _svg(64, body), (), (), note)
