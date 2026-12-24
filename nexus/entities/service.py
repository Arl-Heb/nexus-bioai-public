"""Index what runs named, and look up where else it was named."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from nexus.entities.extract import (
    MATCHED_ON,
    MATCHED_THROUGH_ANNOTATION,
    ExtractedEntity,
    entities_in,
    genes_behind,
)
from nexus.entities.models import RunEntity
from nexus.experiments.models import AnalysisRun


@dataclass(frozen=True)
class Appearance:
    run_id: UUID
    run_kind: str
    role: str
    label: str
    matched_on: str
    """What the other end rests on. A run that worked in probes meets a run that worked in
    genes only through an annotation, and the reader should see which it was."""


@dataclass(frozen=True)
class EntityLinks:
    entity_id: str
    kind: str
    label: str
    role: str
    matched_on: str
    appears_in: list[Appearance]


def index_run(
    session: Session, run: AnalysisRun, *, annotation: Mapping[str, str] | None = None
) -> int:
    """Replaces anything indexed for this run before.

    With an annotation, a run that worked in probes also indexes the genes behind them, so it
    can meet a run that worked in genes. Those rows say they came through the annotation.
    """
    if run.result is None:
        return 0
    found = entities_in(run.kind, run.result)
    through = genes_behind(found, annotation) if annotation else []
    session.execute(delete(RunEntity).where(RunEntity.run_id == run.id))
    session.add_all(
        RunEntity(
            run_id=run.id,
            project_id=run.project_id,
            kind=entity.kind,
            entity_id=entity.entity_id,
            label=entity.label,
            role=entity.role,
            rank=entity.rank,
            matched_on=basis,
        )
        for entities, basis in ((found, MATCHED_ON), (through, MATCHED_THROUGH_ANNOTATION))
        for entity in entities
    )
    session.commit()
    return len(found) + len(through)


def entities_of_run(
    session: Session,
    run_id: UUID,
    *,
    limit: int = 200,
    project_ids: Collection[UUID] | None = None,
) -> list[EntityLinks]:
    """Only links to runs the reader may see. Even saying "it's somewhere else too" would leak."""
    mine = session.scalars(
        select(RunEntity)
        .where(RunEntity.run_id == run_id)
        .order_by(RunEntity.rank, RunEntity.entity_id)
        .limit(limit)
    ).all()
    if not mine:
        return []
    elsewhere = _elsewhere(session, mine, run_id, project_ids)
    return [
        EntityLinks(
            entity_id=row.entity_id,
            kind=row.kind,
            label=row.label,
            role=row.role,
            matched_on=row.matched_on,
            appears_in=elsewhere.get((row.kind, row.entity_id), []),
        )
        for row in mine
    ]


def _elsewhere(
    session: Session,
    mine: Sequence[RunEntity],
    run_id: UUID,
    project_ids: Collection[UUID] | None,
) -> dict[tuple[str, str], list[Appearance]]:
    """One query for all of them."""
    wanted = {(row.kind, row.entity_id) for row in mine}
    query = (
        select(RunEntity, AnalysisRun.kind)
        .join(AnalysisRun, AnalysisRun.id == RunEntity.run_id)
        .where(
            RunEntity.run_id != run_id,
            RunEntity.kind.in_({kind for kind, _ in wanted}),
            RunEntity.entity_id.in_({entity for _, entity in wanted}),
        )
        .order_by(RunEntity.rank, RunEntity.run_id)
    )
    if project_ids is not None:
        query = query.where(RunEntity.project_id.in_(project_ids))
    found: dict[tuple[str, str], list[Appearance]] = {}
    for row, run_kind in session.execute(query):
        key = (row.kind, row.entity_id)
        # The pair of IN clauses can match a kind from one wanted entity and an identifier
        # from another, so the pair itself is checked here.
        if key in wanted:
            found.setdefault(key, []).append(
                Appearance(
                    run_id=row.run_id,
                    run_kind=run_kind,
                    role=row.role,
                    label=row.label,
                    matched_on=row.matched_on,
                )
            )
    return found


def index_everything(session: Session, *, project_id: UUID | None = None) -> tuple[int, int]:
    """Backfill for older runs. One at a time, since results can be several megabytes."""
    query = select(AnalysisRun.id).where(AnalysisRun.status == "succeeded")
    if project_id is not None:
        query = query.where(AnalysisRun.project_id == project_id)
    runs = 0
    entities = 0
    for (identifier,) in session.execute(query.order_by(AnalysisRun.created_at)):
        run = session.get(AnalysisRun, identifier)
        if run is None:
            continue
        entities += index_run(session, run)
        runs += 1
        session.expunge(run)
    return runs, entities


def extracted_for(kind: str, result: dict[str, object]) -> list[ExtractedEntity]:
    """No database needed. Handy for tests."""
    return entities_in(kind, result)


def shared_between(
    session: Session, run_ids: Sequence[UUID]
) -> list[tuple[str, str, list[tuple[UUID, str, str]]]]:
    """Things more than one run named, most shared first.

    Doesn't check access: pass only runs the caller may see.
    """
    if len(run_ids) < 2:
        return []
    rows = session.execute(
        select(RunEntity, AnalysisRun.kind)
        .join(AnalysisRun, AnalysisRun.id == RunEntity.run_id)
        .where(RunEntity.run_id.in_(run_ids))
        .order_by(RunEntity.rank, RunEntity.entity_id)
    ).all()
    grouped: dict[tuple[str, str], list[tuple[UUID, str, str]]] = {}
    labels: dict[tuple[str, str], str] = {}
    best: dict[tuple[str, str], int] = {}
    for row, run_kind in rows:
        key = (row.kind, row.entity_id)
        grouped.setdefault(key, []).append((row.run_id, run_kind, row.role))
        labels.setdefault(key, row.label or row.entity_id)
        best[key] = min(best.get(key, row.rank), row.rank)
    agreed = [
        (key, where) for key, where in grouped.items() if len({run for run, _, _ in where}) > 1
    ]
    agreed.sort(key=lambda item: (-len({run for run, _, _ in item[1]}), best[item[0]]))
    return [(labels[key], key[0], where) for key, where in agreed]
