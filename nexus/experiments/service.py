"""Submit, inspect and compare runs."""

from collections.abc import Collection, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from nexus.core.audit import record_event
from nexus.core.errors import ConflictError, InvalidInputError, NotFoundError
from nexus.datasets.service import get_version
from nexus.engines.base import ModelEngine
from nexus.engines.registry import get_engine
from nexus.experiments.models import AnalysisRun, ModelRecord, RunStatus
from nexus.projects.service import get_project


def submit_run(
    session: Session,
    *,
    project_id: UUID,
    dataset_version_id: UUID,
    kind: str,
    config: dict[str, Any],
    rerun_of_id: UUID | None = None,
) -> AnalysisRun:
    engine = get_engine(kind)
    get_project(session, project_id)
    dataset = get_version(session, dataset_version_id)
    if dataset.parsed_manifest.biology.modality is not engine.modality:
        raise InvalidInputError(f"{kind} needs {engine.modality} data")
    try:
        parsed = engine.config_type.model_validate(config)
    except ValidationError as error:
        raise InvalidInputError(
            "The configuration is not valid",
            [
                {"field": ".".join(map(str, item["loc"])), "message": item["msg"]}
                for item in error.errors()
            ],
        ) from None
    # Stored with every default filled in, so later changes to defaults do not alter the run.
    stored = parsed.model_dump(mode="json")
    if "model_id" in stored:
        get_model(session, UUID(stored["model_id"]))
    if "reference_dataset_version_id" in stored:
        reference = get_version(session, UUID(stored["reference_dataset_version_id"]))
        if reference.id == dataset.id:
            raise InvalidInputError("The reference must be a different dataset version")
        # Most engines compare like with like; a profile search's reference is a library of
        # family models, which is a modality of its own.
        allowed = getattr(engine, "reference_modalities", None) or {engine.modality}
        if reference.parsed_manifest.biology.modality not in allowed:
            raise InvalidInputError(
                "The reference must be "
                + " or ".join(sorted(str(item) for item in allowed))
                + " data"
            )
    run = AnalysisRun(
        project_id=project_id,
        dataset_version_id=dataset_version_id,
        rerun_of_id=rerun_of_id,
        kind=kind,
        config=stored,
    )
    session.add(run)
    record_event(session, "run.submitted", run, kind=kind)
    session.commit()
    return run


def rerun(session: Session, run_id: UUID) -> AnalysisRun:
    original = get_run(session, run_id)
    return submit_run(
        session,
        project_id=original.project_id,
        dataset_version_id=original.dataset_version_id,
        kind=original.kind,
        config=original.config,
        rerun_of_id=original.id,
    )


def get_run(session: Session, run_id: UUID) -> AnalysisRun:
    run = session.get(AnalysisRun, run_id)
    if run is None:
        raise NotFoundError(f"Run {run_id} does not exist")
    return run


def get_finished_run(session: Session, run_id: UUID) -> AnalysisRun:
    """Raises with the reason if there are no results."""
    run = get_run(session, run_id)
    if run.status != "succeeded":
        raise ConflictError(f"Run {run_id} has no results; its status is {run.status}")
    return run


def list_runs(
    session: Session,
    *,
    project_id: UUID | None = None,
    status: RunStatus | None = None,
    limit: int = 50,
    offset: int = 0,
    project_ids: Collection[UUID] | None = None,
) -> tuple[Sequence[AnalysisRun], int]:
    query = select(AnalysisRun)
    if project_ids is not None:
        query = query.where(AnalysisRun.project_id.in_(project_ids))
    if project_id:
        query = query.where(AnalysisRun.project_id == project_id)
    if status:
        query = query.where(AnalysisRun.status == status)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    page = query.order_by(AnalysisRun.created_at.desc(), AnalysisRun.id)
    return session.scalars(page.limit(limit).offset(offset)).all(), total


ACTIVITY_LAG_SECONDS = 2.0
"""How far behind the clock an activity watermark is held.

A row is stamped when it is updated and becomes visible when its transaction commits, so a
watermark taken from the clock can run ahead of a change that is still in flight. Holding it
a couple of seconds back is longer than any transaction that writes a run's state, and the
cost of being wrong the other way is only that a reader sees a change it has already seen.
"""


def runs_changed_since(
    session: Session,
    *,
    since: datetime | None,
    limit: int = 200,
    project_ids: Collection[UUID] | None = None,
) -> tuple[Sequence[AnalysisRun], datetime]:
    """Runs that moved since `since`, and the watermark for next time.

    The watermark lags by ACTIVITY_LAG_SECONDS so nothing is missed. A run can show up twice, so
    match on its id.
    """
    now = session.scalar(select(func.clock_timestamp()))
    watermark = (now or datetime.now(UTC)) - timedelta(seconds=ACTIVITY_LAG_SECONDS)
    query = select(AnalysisRun)
    if project_ids is not None:
        query = query.where(AnalysisRun.project_id.in_(project_ids))
    if since is not None:
        query = query.where(AnalysisRun.updated_at >= since)
    ordered = query.order_by(AnalysisRun.updated_at, AnalysisRun.id).limit(limit)
    changed = session.scalars(ordered).all()
    if len(changed) == limit and changed:
        # The page stopped short of the present, so the watermark is where it stopped. The
        # reader asks again straight away and catches up rather than skipping the rest.
        watermark = changed[-1].updated_at
    return changed, watermark


def get_model(session: Session, model_id: UUID) -> ModelRecord:
    model = session.get(ModelRecord, model_id)
    if model is None:
        raise NotFoundError(f"Model {model_id} does not exist")
    return model


def model_card(session: Session, model_id: UUID) -> str:
    """Includes any external validations done since."""
    model = get_model(session, model_id)
    run = get_finished_run(session, model.run_id)
    engine = get_engine(run.kind)
    if not isinstance(engine, ModelEngine):
        raise InvalidInputError(f"{run.kind} does not describe its models")
    evaluations = session.scalars(
        select(AnalysisRun)
        .where(
            AnalysisRun.config["model_id"].astext == str(model_id),
            AnalysisRun.status == "succeeded",
        )
        .order_by(AnalysisRun.created_at)
    )
    return engine.render_model_card(
        model.name,
        run.result or {},
        run.dataset_version.parsed_manifest,
        run.provenance or {},
        [(item.result or {}, item.provenance or {}) for item in evaluations],
    )


def compare_runs(session: Session, run_ids: Sequence[UUID]) -> dict[str, Any]:
    """Settings that differ, beside each model's held-out metrics."""
    runs = [get_finished_run(session, run_id) for run_id in dict.fromkeys(run_ids)]
    if len({run.kind for run in runs}) > 1:
        raise InvalidInputError("Only runs of the same kind can be compared")
    keys = sorted({key for run in runs for key in run.config})
    differences = {
        key: {str(run.id): run.config.get(key) for run in runs}
        for key in keys
        if any(run.config.get(key) != runs[0].config.get(key) for run in runs)
    }
    return {
        "runs": [
            {
                "run_id": run.id,
                "dataset_version_id": run.dataset_version_id,
                "models": {model.name: model.metrics for model in run.models},
            }
            for run in runs
        ],
        "config_differences": differences,
        "same_dataset_version": len({run.dataset_version_id for run in runs}) == 1,
    }
