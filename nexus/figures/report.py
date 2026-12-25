"""The figures section at the end of a report. Links rather than embedded pictures, so they can't go
stale.
"""

from collections.abc import Mapping
from typing import Any

from nexus.engines.reporting import agree, escape, many
from nexus.figures.export import FORMATS
from nexus.figures.specs import figures_for

_PATH = "/api/v1/runs/{run_id}/figures/{key}"


def figures_section(kind: str, result: Mapping[str, Any], run_id: object) -> list[str]:
    figures = figures_for(kind, result)
    if not figures:
        return []
    lines = [
        "## Figures",
        "",
        f"{many(len(figures), 'figure')} {agree(len(figures), 'is', 'are')} built from this "
        "result. Each one is served as a Vega-Lite "
        f"specification with its data inside it (`vl.json`), as the rows it draws (`csv`), and "
        f"as a picture (`svg`, `png`):",
        "",
    ]
    for figure in figures:
        lines.append(f"- **{escape(figure.title)}**")
        # The bullet already carries the title, so the description leads with what follows it.
        said = figure.description.removeprefix(figure.title.rstrip(".") + ".").strip()
        lines.append(f"  {escape(said)}")
        path = _PATH.format(run_id=run_id, key=figure.key)
        lines.append(f"  `{path}.` plus one of {', '.join(FORMATS)}")
    lines.append("")
    return lines
