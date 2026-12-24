"""Write several runs up as one document. Nothing is recalculated."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

HEADING = "#"
SHARED_LIMIT = 40
"""Things named by more than one run that the study lists. Past this it is a table, and the
runs' own results are where a reader should go for it."""


NOTES_PER_RUN = 20
"""Notes carried into the study for one run. A notebook longer than this is read in the
notebook, where it can be paged, not pasted whole into a document about the results."""


@dataclass(frozen=True)
class StudyNote:
    """A person's note, word for word."""

    body: str
    written_at: datetime | None = None
    pinned_figure: str | None = None


@dataclass(frozen=True)
class StudyRun:
    run_id: UUID
    kind: str
    dataset: str
    status: str
    created_at: datetime | None
    result: Mapping[str, Any]
    report: str | None = None
    notes: Sequence[StudyNote] = ()


@dataclass(frozen=True)
class SharedFinding:
    label: str
    kind: str
    named_by: list[tuple[UUID, str, str]] = field(default_factory=list)
    """Run, that run's engine, and the role the thing had there."""


def build_study_report(
    *,
    title: str,
    runs: Sequence[StudyRun],
    shared: Sequence[SharedFinding] = (),
    written_at: datetime | None = None,
    matched_on: str = "",
) -> str:
    """As Markdown."""
    if not runs:
        raise ValueError("a study is made of runs, and none were given")
    lines = [f"# {title}", ""]
    when = f" on {written_at.date().isoformat()}" if written_at else ""
    lines += [
        f"Written{when} from {len(runs)} runs. Nothing in this document was recalculated: each "
        "section below is the report that run wrote, and the findings in common are the "
        "identifiers the runs named, not a new comparison of their numbers.",
        "",
    ]
    lines += _what_was_run(runs)
    lines += _in_common(shared, runs, matched_on)
    for run in runs:
        lines += _one_run(run)
    lines += _limits(runs)
    return "\n".join(lines).rstrip("\n") + "\n"


def _what_was_run(runs: Sequence[StudyRun]) -> list[str]:
    lines = ["## What was run", ""]
    lines.append("| Run | Engine | Dataset | When | Status |")
    lines.append("| --- | --- | --- | --- | --- |")
    for run in runs:
        when = run.created_at.date().isoformat() if run.created_at else "—"
        lines.append(
            f"| `{run.run_id}` | {run.kind} | {run.dataset or '—'} | {when} | {run.status} |"
        )
    unfinished = [run for run in runs if run.status != "succeeded"]
    lines.append("")
    if unfinished:
        lines += [
            f"{len(unfinished)} of these runs did not succeed, and are listed so that the study "
            "says what was attempted rather than only what worked.",
            "",
        ]
    return lines


def _in_common(
    shared: Sequence[SharedFinding], runs: Sequence[StudyRun], matched_on: str
) -> list[str]:
    lines = ["## What the runs named in common", ""]
    if not shared:
        lines += [
            "No gene, taxon, compound or term was named by more than one of these runs. That "
            "is a finding of a kind: these runs did not corroborate one another, whatever "
            "each found on its own.",
            "",
        ]
        return lines
    kinds = {run.run_id: run.kind for run in runs}
    lines.append("| Named | Kind | Named by |")
    lines.append("| --- | --- | --- |")
    for finding in shared[:SHARED_LIMIT]:
        where = "; ".join(
            f"{kinds.get(run_id, engine)}: {role}" for run_id, engine, role in finding.named_by
        )
        lines.append(f"| {finding.label} | {finding.kind} | {where} |")
    lines.append("")
    if len(shared) > SHARED_LIMIT:
        lines += [
            f"{len(shared) - SHARED_LIMIT} more were named by more than one run and are left "
            "out of this table; the runs' own results hold all of them.",
            "",
        ]
    if matched_on:
        lines += [
            f"Two runs name the same thing when their identifiers agree ({matched_on}). "
            "Nothing here is matched by similarity of name. A run that worked in probes also "
            "names the genes its own platform's annotation gives for them, where the dataset "
            "carried one, and such a row says which probe it was measured as; a study whose "
            "runs identify the same gene in different ways and carry no annotation will show "
            "no overlap even where there is one.",
            "",
        ]
    return lines


def _one_run(run: StudyRun) -> list[str]:
    named, body = _titled(run.report)
    heading = named or run.kind
    lines = [f"## {heading} — {run.dataset or run.run_id}", ""]
    lines += _notes(run)
    if run.report is None:
        return [*lines, f"This run wrote no report. Its status is {run.status}.", ""]
    return [*lines, _demoted(body), ""]


def _notes(run: StudyRun) -> list[str]:
    """Quoted, so it's clear a person wrote them and their headings don't break the outline."""
    if not run.notes:
        return []
    lines = ["### Noted by hand, not by the engine", ""]
    for note in run.notes[:NOTES_PER_RUN]:
        for line in note.body.strip().splitlines():
            lines.append(f"> {line}".rstrip())
        said = []
        if note.written_at:
            said.append(f"written {note.written_at.date().isoformat()}")
        if note.pinned_figure:
            said.append(f"about the {note.pinned_figure.replace('_', ' ')} figure")
        if said:
            lines += [">", f"> — {', '.join(said)}"]
        lines.append("")
    if len(run.notes) > NOTES_PER_RUN:
        left = len(run.notes) - NOTES_PER_RUN
        lines += [f"{left} further notes on this run are in the notebook.", ""]
    return lines


def _titled(report: str | None) -> tuple[str, str]:
    """Drop the report's title; the section heading already has it."""
    if report is None:
        return "", ""
    lines = report.splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        if line.startswith("# "):
            return line[2:].strip(), "\n".join(lines[index + 1 :]).lstrip("\n")
        break
    return "", report


def _demoted(report: str) -> str:
    """Push headings down a level. Skips code fences, where # isn't a heading."""
    lines = []
    fenced = False
    for line in report.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not fenced and line.startswith(HEADING):
            line = HEADING + line
        lines.append(line)
    return "\n".join(lines).strip("\n")


def _limits(runs: Sequence[StudyRun]) -> list[str]:
    """Every limit once, with who said it."""
    said: dict[str, list[str]] = {}
    for run in runs:
        for field_name in ("limitations", "warnings"):
            for line in run.result.get(field_name, []) or []:
                if isinstance(line, str) and line.strip():
                    said.setdefault(line.strip(), []).append(run.kind)
    if not said:
        return []
    lines = ["## Limits", "", "Every limit these runs stated, collected. None is repeated.", ""]
    for text, kinds in said.items():
        who = ", ".join(sorted(set(kinds)))
        lines.append(f"- {text} *({who})*")
    lines.append("")
    return lines
