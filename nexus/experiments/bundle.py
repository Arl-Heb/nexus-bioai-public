"""Pack a run into a zip: results, report, figures and tables.

Same run, same bytes: timestamps are fixed, so two copies can be compared by checksum. Nothing in it
links back to the server.
"""

import json
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Any
from uuid import UUID

from nexus.figures import RendererMissingError, figure_bytes
from nexus.figures.specs import Figure

# Every entry is stamped with this rather than the moment of the download, so that the same run
# packs to the same bytes. 1980-01-01 is the earliest a zip entry can hold.
_STAMP = (1980, 1, 1, 0, 0, 0)
# The pictures are written only when the drawing library is there; the rest never depends on it.
PICTURE_FORMATS = ("svg", "png")


@dataclass(frozen=True)
class BundleTable:
    name: str
    content: bytes


def _readme(
    run_id: UUID,
    kind: str,
    figures: Sequence[Figure],
    tables: Sequence[BundleTable],
    *,
    drawn: bool,
    reported: bool,
) -> str:
    lines = [
        f"# NEXUS BioAI run {run_id}",
        "",
        f"Engine: `{kind}`",
        "",
        "## What is in here",
        "",
        "- `results.json` — the run's result exactly as the application stores it, and the "
        "provenance beside it: the dataset version, the code version, and the configuration "
        "the run was given.",
    ]
    if reported:
        lines.append("- `report.md` — the written report, including its stated limitations.")
    if figures:
        lines += [
            "- `figures/<name>.vl.json` — each figure as a Vega-Lite specification. The data is "
            "inside the specification, so a figure draws without this application and without "
            "a network.",
            "- `figures/<name>.csv` — the rows behind each figure, for checking it or redrawing "
            "it elsewhere.",
        ]
        lines.append(
            "- `figures/<name>.svg` and `.png` — the figures drawn."
            if drawn
            else "- The drawn pictures are not in this archive: the optional rendering library "
            "was not installed where it was packed. The specifications and the rows are."
        )
    if tables:
        lines.append(
            "- `tables/<name>.csv` — the full tables the run wrote. The result keeps only the "
            "rows worth showing; these hold every row."
        )
    lines += [
        "",
        "## What it does not say",
        "",
        "Nothing here is a clinical result. The limitations in the report apply to every number "
        "in this archive, and a figure carried out of its report loses them, so keep the two "
        "together.",
        "",
    ]
    return "\n".join(lines)


def _figure_entries(
    figures: Sequence[Figure], *, pictures: bool
) -> tuple[list[tuple[str, bytes]], bool]:
    """Spec and rows always, pictures if we can draw them."""
    entries: list[tuple[str, bytes]] = []
    drawn = False
    for figure in figures:
        entries.append(
            (
                f"figures/{figure.key}.vl.json",
                json.dumps(figure.spec, indent=2, sort_keys=True).encode(),
            )
        )
        entries.append((f"figures/{figure.key}.csv", figure_bytes(figure.spec, "csv")))
        if not pictures:
            continue
        for shape in PICTURE_FORMATS:
            try:
                entries.append((f"figures/{figure.key}.{shape}", figure_bytes(figure.spec, shape)))
            except RendererMissingError:
                # The specification and the rows are already in; a missing drawing library
                # costs the pictures and nothing else, and the README says so.
                break
            else:
                drawn = True
    return entries, drawn


def _pack(entries: Sequence[tuple[str, bytes]]) -> bytes:
    """Sorted, with fixed timestamps."""
    packed = BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(entries):
            archive.writestr(zipfile.ZipInfo(name, _STAMP), content)
    return packed.getvalue()


def build_bundle(
    *,
    run_id: UUID,
    kind: str,
    result: Mapping[str, Any],
    provenance: Mapping[str, Any],
    figures: Sequence[Figure],
    report: bytes | None = None,
    tables: Sequence[BundleTable] = (),
    pictures: bool = True,
) -> bytes:
    entries, drawn = _figure_entries(figures, pictures=pictures)
    body = {
        "run_id": str(run_id),
        "kind": kind,
        "provenance": dict(provenance),
        "result": dict(result),
    }
    entries.append(("results.json", json.dumps(body, indent=2, sort_keys=True).encode()))
    if report is not None:
        entries.append(("report.md", report))
    for table in tables:
        entries.append((f"tables/{table.name}.csv", table.content))
    entries.append(
        (
            "README.md",
            _readme(
                run_id,
                kind,
                figures,
                tables,
                drawn=drawn,
                reported=report is not None,
            ).encode(),
        )
    )
    packed = BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(entries):
            archive.writestr(zipfile.ZipInfo(name, _STAMP), content)
    return packed.getvalue()


@dataclass(frozen=True)
class BundleRun:
    run_id: UUID
    kind: str
    result: Mapping[str, Any]
    provenance: Mapping[str, Any]
    report: bytes | None = None


def build_study_bundle(
    *,
    study: str,
    runs: Sequence[BundleRun],
    figures: Sequence[Figure] = (),
    pictures: bool = True,
) -> bytes:
    """The study on top, each run under its own id."""
    entries, _ = _figure_entries(figures, pictures=pictures)
    entries.append(("study.md", study.encode()))
    for run in runs:
        body = {
            "run_id": str(run.run_id),
            "kind": run.kind,
            "provenance": dict(run.provenance),
            "result": dict(run.result),
        }
        entries.append(
            (f"runs/{run.run_id}/results.json", json.dumps(body, indent=2, sort_keys=True).encode())
        )
        if run.report is not None:
            entries.append((f"runs/{run.run_id}/report.md", run.report))
    entries.append(("README.md", _study_readme(runs, drawn=bool(figures)).encode()))
    return _pack(entries)


def _study_readme(runs: Sequence[BundleRun], *, drawn: bool) -> str:
    lines = [
        f"# NEXUS BioAI study of {len(runs)} runs",
        "",
        "`study.md` is the study: what was run, what the runs named in common, each run's own",
        "report inside it, and every limit any of them stated. Nothing in it was recalculated.",
        "",
        "Under `runs/` is each run as it stands on its own: `results.json` with the numbers and",
        "the provenance of the data they came from, and `report.md` where the run wrote one.",
        "",
    ]
    if drawn:
        lines += [
            "`figures/` holds every figure of every run, each as its specification, as the rows",
            "behind it, and drawn. A figure's name begins with the run it belongs to, because",
            "two runs of one engine draw the same figures.",
            "",
        ]
    lines += [
        "Nothing here points back at a server, so this archive opens with no application",
        "running. NEXUS BioAI is a research tool: nothing in it is clinically validated.",
        "",
    ]
    return "\n".join(lines)


def _comparison_readme(runs: Sequence[BundleRun], *, same_dataset: bool, drawn: bool) -> str:
    lines = [
        f"# NEXUS BioAI comparison of {len(runs)} runs",
        "",
        "## The runs",
        "",
    ]
    lines += [f"- `runs/{run.run_id}/` — {run.kind}" for run in runs]
    lines += [
        "",
        "## What is in here",
        "",
        "- `comparison.json` — the runs side by side, which configuration values differ "
        "between them, and whether they were run on the same version of the dataset.",
        "- `runs/<id>/results.json` and `runs/<id>/report.md` — each run on its own.",
    ]
    if drawn:
        lines.append("- `figures/` — the comparison drawn, with the rows behind it.")
    lines += [
        "",
        "## What it does not say",
        "",
        (
            "These runs used the same version of the dataset, so a difference between them is "
            "a difference between the runs."
            if same_dataset
            else "These runs did NOT all use the same version of the dataset, so a difference "
            "between them may be a difference in the data rather than in the method."
        ),
        "",
        "A metric from one run and a metric from another were measured on held-out samples of "
        "the same cohort unless the runs say otherwise, so the comparison says which did better "
        "here, not which will do better elsewhere. Nothing in this archive is a clinical "
        "result.",
        "",
    ]
    return "\n".join(lines)


def build_comparison_bundle(
    *,
    comparison: Mapping[str, Any],
    runs: Sequence[BundleRun],
    figures: Sequence[Figure] = (),
    pictures: bool = True,
) -> bytes:
    entries, _ = _figure_entries(figures, pictures=pictures)
    entries.append(
        (
            "comparison.json",
            # default=str because a comparison names its runs by UUID, which json cannot write.
            json.dumps(dict(comparison), indent=2, sort_keys=True, default=str).encode(),
        )
    )
    for run in runs:
        body = {
            "run_id": str(run.run_id),
            "kind": run.kind,
            "provenance": dict(run.provenance),
            "result": dict(run.result),
        }
        entries.append(
            (
                f"runs/{run.run_id}/results.json",
                json.dumps(body, indent=2, sort_keys=True).encode(),
            )
        )
        if run.report is not None:
            entries.append((f"runs/{run.run_id}/report.md", run.report))
    entries.append(
        (
            "README.md",
            _comparison_readme(
                runs,
                same_dataset=bool(comparison.get("same_dataset_version")),
                drawn=bool(figures),
            ).encode(),
        )
    )
    return _pack(entries)
