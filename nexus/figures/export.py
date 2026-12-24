"""Save a figure as a spec, CSV, SVG or PNG.

The pictures need vl-convert, which is optional. Check renderer_available() first.
"""

import csv
import io
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

# A picture for a reader, not for a pixel count: two device pixels per nominal pixel is what a
# modern display and a decent printer both want.
PNG_SCALE = 2.0
# Vega draws "container" widths at about 200 px in a file, so use a page width.
EXPORT_WIDTH = 760
FORMATS = ("vl.json", "csv", "svg", "png")
MEDIA_TYPES = {
    "vl.json": "application/json",
    "csv": "text/csv",
    "svg": "image/svg+xml",
    "png": "image/png",
}


class RendererMissingError(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            "Drawing a figure needs the optional vl-convert-python package. "
            "Install the figures extra, or ask for the vl.json or csv form instead."
        )


def renderer_available() -> bool:
    """Whether vl-convert is installed."""
    try:
        import vl_convert  # noqa: F401
    except ImportError:
        return False
    return True


def to_svg(spec: Mapping[str, Any]) -> bytes:
    """Adds a title and description, which Vega leaves out and screen readers need."""
    if not renderer_available():
        raise RendererMissingError
    import vl_convert

    drawn = vl_convert.vegalite_to_svg(json.dumps(_sized(spec)))
    return _labelled(_numbered_from_one(drawn), spec).encode()


_PLACEHOLDER = "being-renumbered-"
_GENERATED_ID = re.compile(r'(?:id="|url\(#)((clip|gradient_)(\d+))')
"""The identifiers Vega generates: clip paths and the gradients a colour legend is drawn with.
Both are counted up by the renderer, and both are declared and used inside one document."""


def _numbered_from_one(drawn: str) -> str:
    """Vega numbers clip paths per process, so renumber them or the same figure gives different
    bytes each time.
    """
    renamed: dict[str, str] = {}
    counts: dict[str, int] = {}
    for match in _GENERATED_ID.finditer(drawn):
        whole, prefix = match.group(1), match.group(2)
        if whole in renamed:
            continue
        counts[prefix] = counts.get(prefix, 0) + 1
        renamed[whole] = f"{prefix}{counts[prefix]}"
    if all(old == new for old, new in renamed.items()):
        return drawn
    # Through placeholders, because a new name can be an old one that is still to be replaced.
    for index, old in enumerate(renamed):
        drawn = drawn.replace(f'id="{old}"', f'id="{_PLACEHOLDER}{index}"').replace(
            f"url(#{old})", f"url(#{_PLACEHOLDER}{index})"
        )
    for index, new in enumerate(renamed.values()):
        drawn = drawn.replace(f'id="{_PLACEHOLDER}{index}"', f'id="{new}"').replace(
            f"url(#{_PLACEHOLDER}{index})", f"url(#{new})"
        )
    return drawn


def _sized(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Swap a container width for a fixed one."""
    fixed = dict(spec)
    if fixed.get("width") == "container":
        fixed["width"] = EXPORT_WIDTH
    for key in ("layer", "hconcat", "vconcat", "concat"):
        if isinstance(fixed.get(key), list):
            fixed[key] = [
                _sized(child) if isinstance(child, Mapping) else child for child in fixed[key]
            ]
    return fixed


def _escaped(text: str) -> str:
    """Three replaces, instead of importing xml and setting off bandit."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _labelled(drawn: str, spec: Mapping[str, Any]) -> str:
    description = spec.get("description")
    title = spec.get("title")
    heading = title.get("text") if isinstance(title, Mapping) else title
    if not isinstance(description, str) and not isinstance(heading, str):
        return drawn
    opening = drawn.find(">")
    if not drawn.startswith("<svg") or opening < 0:
        return drawn
    elements = ""
    if isinstance(heading, str):
        elements += f"<title>{_escaped(heading)}</title>"
    if isinstance(description, str):
        elements += f"<desc>{_escaped(description)}</desc>"
    return drawn[: opening + 1] + elements + drawn[opening + 1 :]


def to_png(spec: Mapping[str, Any], scale: float = PNG_SCALE) -> bytes:
    if not renderer_available():
        raise RendererMissingError
    import vl_convert

    return bytes(vl_convert.vegalite_to_png(json.dumps(_sized(spec)), scale=scale))


def rows_of(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every row the figure draws. `layer` says which part a row came from."""
    parts: list[tuple[str, Sequence[Mapping[str, Any]]]] = []
    _collect(spec, parts, inherited=None)
    if len(parts) == 1:
        return [dict(row) for row in parts[0][1]]
    rows: list[dict[str, Any]] = []
    for name, values in parts:
        rows.extend({"layer": name, **row} for row in values)
    return rows


def largest_dataset(spec: Mapping[str, Any]) -> int:
    """Rows in the biggest dataset. Adding them all up would count reference lines too."""
    parts: list[tuple[str, Sequence[Mapping[str, Any]]]] = []
    _collect(spec, parts, inherited=None)
    return max((len(values) for _, values in parts), default=0)


def _collect(
    node: Mapping[str, Any],
    parts: list[tuple[str, Sequence[Mapping[str, Any]]]],
    inherited: Sequence[Mapping[str, Any]] | None,
) -> None:
    data = node.get("data")
    values = data.get("values") if isinstance(data, Mapping) else None
    own = values if isinstance(values, list) else inherited
    children = [
        child
        for key in ("layer", "hconcat", "vconcat", "concat")
        for child in node.get(key, [])
        if isinstance(child, Mapping)
    ]
    if children:
        for child in children:
            _collect(child, parts, own)
        return
    if own:
        parts.append((_name_of(node, len(parts)), own))


def _name_of(node: Mapping[str, Any], index: int) -> str:
    mark = node.get("mark")
    if isinstance(mark, Mapping):
        return str(mark.get("type", f"layer {index + 1}"))
    if isinstance(mark, str):
        return mark
    return f"layer {index + 1}"


def _is_picture(value: object) -> bool:
    return isinstance(value, str) and value.startswith("data:image/")


def to_csv(spec: Mapping[str, Any]) -> bytes:
    """Leaves out columns that hold embedded pictures."""
    rows = rows_of(spec)
    if not rows:
        return b""
    drawings = {column for row in rows for column, value in row.items() if _is_picture(value)}
    columns: list[str] = []
    for row in rows:
        columns.extend(column for column in row if column not in columns and column not in drawings)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def to_bytes(spec: Mapping[str, Any], shape: str) -> bytes:
    if shape == "vl.json":
        return json.dumps(spec, indent=2, sort_keys=True).encode()
    if shape == "csv":
        return to_csv(spec)
    if shape == "svg":
        return to_svg(spec)
    if shape == "png":
        return to_png(spec)
    raise ValueError(f"A figure can be exported as {', '.join(FORMATS)}, not as {shape!r}")
