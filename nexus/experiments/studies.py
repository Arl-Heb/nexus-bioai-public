"""Gather several finished runs into one study, for the API and the command line alike."""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy.orm import Session

from nexus.entities.extract import MATCHED_ON
from nexus.entities.service import shared_between
from nexus.experiments import service
from nexus.experiments.bundle import BundleRun, build_study_bundle
from nexus.experiments.models import AnalysisRun
from nexus.experiments.study import (
    NOTES_PER_RUN,
    SharedFinding,
    StudyNote,
    StudyRun,
    build_study_report,
)
from nexus.figures import Figure, figures_for
from nexus.figures.specs import shared_findings
from nexus.notebook import service as notebook


def dataset_name(run: AnalysisRun) -> str:
    """From the provenance."""
    dataset = (run.provenance or {}).get("dataset") or {}
    name = dataset.get("name") or dataset.get("dataset_id") or ""
    version = dataset.get("version")
    return f"{name} v{version}" if name and version else str(name)


def gather_study(
    session: Session,
    run_ids: Sequence[UUID],
    read_report: Callable[[AnalysisRun], str | None],
    title: str,
    seen: Callable[[AnalysisRun], None] | None = None,
) -> tuple[str, list[BundleRun], list[Figure]]:
    """The study document, the runs packed for an archive, and every figure to draw.

    ``read_report`` fetches a run's own report from wherever the caller keeps it, and ``seen``
    is where an audited caller records the read. Nothing here recalculates anything.
    """
    runs: list[StudyRun] = []
    packed: list[BundleRun] = []
    figures: list[Figure] = []
    for identifier in run_ids:
        run = service.get_run(session, identifier)
        if seen is not None:
            seen(run)
        report = read_report(run)
        written, _ = notebook.list_notes(session, limit=NOTES_PER_RUN + 1, offset=0, run_id=run.id)
        runs.append(
            StudyRun(
                notes=[
                    StudyNote(
                        body=note.body,
                        written_at=note.created_at,
                        pinned_figure=note.pinned_figure,
                    )
                    # Oldest first: a notebook reads as the thinking happened, and the list
                    # comes back newest first because that is what a notebook page wants.
                    for note in reversed(written)
                ],
                run_id=run.id,
                kind=run.kind,
                dataset=dataset_name(run),
                status=run.status,
                created_at=run.created_at,
                result=run.result or {},
                report=report,
            )
        )
        packed.append(
            BundleRun(
                run_id=run.id,
                kind=run.kind,
                result=run.result or {},
                provenance=run.provenance or {},
                report=report.encode() if report else None,
            )
        )
        figures.extend(
            figure.renamed(f"{run.id}-{figure.key}")
            for figure in figures_for(run.kind, run.result or {})
        )
    agreed = shared_between(session, list(run_ids))
    grid = shared_findings(
        [
            {
                "label": label,
                "kind": kind,
                "named_by": [
                    {"run_id": str(run), "run_kind": run_kind, "role": role}
                    for run, run_kind, role in where
                ],
            }
            for label, kind, where in agreed
        ],
        runs=[{"run_id": str(run.run_id), "run_kind": run.kind} for run in runs],
    )
    if grid is not None:
        # Drawn first, so the one figure about the study as a whole is not buried in the runs'.
        figures.insert(0, grid)
    document = build_study_report(
        title=title,
        runs=runs,
        shared=[
            SharedFinding(label=label, kind=kind, named_by=where) for label, kind, where in agreed
        ],
        written_at=datetime.now(UTC),
        matched_on=MATCHED_ON,
    )
    return document, packed, figures


def study_archive(
    document: str,
    runs: Sequence[BundleRun],
    figures: Sequence[Figure],
    *,
    pictures: bool,
) -> bytes:
    """The study and its figures as a zip."""
    return build_study_bundle(
        study=document, runs=list(runs), figures=list(figures), pictures=pictures
    )
