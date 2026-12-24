"""Counts for the overview. Everything else goes through the normal services. Only covers projects
the key can see.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session, selectinload

from nexus.accounts.models import ApiKey
from nexus.core.audit import AuditEvent
from nexus.datasets.models import Dataset, DatasetVersion, IngestionJob
from nexus.experiments.models import AnalysisRun, ModelRecord
from nexus.projects.models import Project

RUN_STATUSES = ("queued", "running", "succeeded", "failed")


@dataclass(frozen=True)
class Totals:
    projects: int
    datasets: int
    dataset_versions: int
    runs: int
    models: int
    runs_by_status: dict[str, int]
    reports: int


def _visible_runs(project_ids: Collection[UUID] | None) -> Select[AnalysisRun]:
    query = select(AnalysisRun)
    if project_ids is not None:
        query = query.where(AnalysisRun.project_id.in_(project_ids))
    return query


def _count(session: Session, query: Select[Any]) -> int:
    return int(session.scalar(select(func.count()).select_from(query.subquery())) or 0)


def totals(session: Session, project_ids: Collection[UUID] | None) -> Totals:
    runs = _visible_runs(project_ids)
    projects = select(Project)
    if project_ids is not None:
        projects = projects.where(Project.id.in_(project_ids))
    by_status = {
        status: _count(session, runs.where(AnalysisRun.status == status)) for status in RUN_STATUSES
    }
    models = select(ModelRecord).where(
        ModelRecord.run_id.in_(runs.with_only_columns(AnalysisRun.id))
    )
    return Totals(
        projects=_count(session, projects),
        datasets=_count(session, select(Dataset)),
        dataset_versions=_count(session, select(DatasetVersion)),
        runs=sum(by_status.values()),
        models=_count(session, models),
        runs_by_status=by_status,
        reports=_count(session, runs.where(AnalysisRun.report_key.is_not(None))),
    )


def recent_runs(
    session: Session, project_ids: Collection[UUID] | None, limit: int = 8
) -> Sequence[AnalysisRun]:
    query = (
        _visible_runs(project_ids)
        .options(selectinload(AnalysisRun.dataset_version).selectinload(DatasetVersion.dataset))
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id)
        .limit(limit)
    )
    return list(session.scalars(query).all())


def runs_by_kind(session: Session, project_ids: Collection[UUID] | None) -> list[tuple[str, int]]:
    runs = _visible_runs(project_ids).subquery()
    rows = session.execute(
        select(runs.c.kind, func.count())
        .group_by(runs.c.kind)
        .order_by(func.count().desc(), runs.c.kind)
    ).all()
    return [(str(kind), int(count)) for kind, count in rows]


def runs_per_day(
    session: Session, project_ids: Collection[UUID] | None, days: int = 14
) -> list[tuple[str, int]]:
    """Includes days with none."""
    first = (datetime.now(UTC) - timedelta(days=days - 1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    runs = _visible_runs(project_ids).where(AnalysisRun.created_at >= first).subquery()
    day = func.date_trunc("day", runs.c.created_at)
    counted = {
        str(moment.date()): int(count)
        for moment, count in session.execute(select(day, func.count()).group_by(day)).all()
    }
    return [
        (
            str((first + timedelta(days=offset)).date()),
            counted.get(str((first + timedelta(days=offset)).date()), 0),
        )
        for offset in range(days)
    ]


def datasets_by_modality(session: Session) -> list[tuple[str, int]]:
    rows = session.execute(
        select(Dataset.modality, func.count())
        .group_by(Dataset.modality)
        .order_by(func.count().desc(), Dataset.modality)
    ).all()
    return [(str(modality), int(count)) for modality, count in rows]


def recent_ingestion_jobs(session: Session, limit: int = 6) -> Sequence[IngestionJob]:
    query = (
        select(IngestionJob).order_by(IngestionJob.created_at.desc(), IngestionJob.id).limit(limit)
    )
    return list(session.scalars(query).all())


def latest_versions(session: Session, slugs: Collection[str]) -> dict[str, DatasetVersion]:
    if not slugs:
        return {}
    query = (
        select(Dataset.slug, DatasetVersion)
        .join(DatasetVersion, DatasetVersion.dataset_id == Dataset.id)
        .where(Dataset.slug.in_(slugs))
        .order_by(Dataset.slug, DatasetVersion.version)
    )
    newest: dict[str, DatasetVersion] = {}
    for slug, version in session.execute(query).all():
        newest[str(slug)] = version
    return newest


def recent_models(
    session: Session, project_ids: Collection[UUID] | None, limit: int = 40
) -> list[tuple[ModelRecord, str]]:
    visible = _visible_runs(project_ids).subquery()
    query = (
        select(ModelRecord, visible.c.kind)
        .join(visible, ModelRecord.run_id == visible.c.id)
        .order_by(ModelRecord.created_at.desc(), ModelRecord.id)
        .limit(limit)
    )
    return [(model, str(kind)) for model, kind in session.execute(query).all()]


def models_of_runs(session: Session, run_ids: Collection[UUID]) -> dict[UUID, list[ModelRecord]]:
    if not run_ids:
        return {}
    found: dict[UUID, list[ModelRecord]] = {}
    for model in session.scalars(select(ModelRecord).where(ModelRecord.run_id.in_(run_ids))):
        found.setdefault(model.run_id, []).append(model)
    return found


def runs_for_versions(
    session: Session,
    version_ids: Collection[UUID],
    project_ids: Collection[UUID] | None,
    limit: int = 20,
) -> Sequence[AnalysisRun]:
    if not version_ids:
        return []
    query = (
        _visible_runs(project_ids)
        .where(AnalysisRun.dataset_version_id.in_(version_ids))
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id)
        .limit(limit)
    )
    return list(session.scalars(query).all())


def recent_activity(session: Session, limit: int = 12) -> list[tuple[AuditEvent, str | None]]:
    """With the key's name, if there is one."""
    query = (
        select(AuditEvent, ApiKey.name)
        .outerjoin(ApiKey, ApiKey.id == AuditEvent.actor_api_key_id)
        .order_by(AuditEvent.created_at.desc(), AuditEvent.id)
        .limit(limit)
    )
    return [(event, name) for event, name in session.execute(query).all()]


def active_keys(session: Session) -> tuple[int, int]:
    """Total, and how many still work."""
    now = datetime.now(UTC)
    usable = select(ApiKey).where(
        ApiKey.revoked_at.is_(None),
        (ApiKey.expires_at.is_(None)) | (ApiKey.expires_at > now),
    )
    return _count(session, select(ApiKey)), _count(session, usable)
