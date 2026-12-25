"""Checking that what the database says is stored is still in the store.

A missing object is quiet: the run keeps its result, its figures still draw, and only a reader
asking for the report finds out.
"""

from typing import Literal

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from nexus.core.errors import StorageError
from nexus.core.storage import LocalObjectStore
from nexus.datasets.models import DatasetFile
from nexus.engines.registry import ENGINES
from nexus.experiments.models import AnalysisRun, ModelRecord

ObjectKind = Literal["dataset file", "report", "table", "model"]


class BrokenObject(BaseModel):
    kind: ObjectKind = Field(description="What the missing object was stored as")
    name: str = Field(description="The file, table or model name it was stored under")
    owner: str = Field(description="The run or dataset version that names it")
    key: str = Field(description="The storage key, which is the content's own digest")
    problem: str = Field(description="Missing, or present with the wrong content")
    named_by: int = Field(description="How many records point at this same object")


class StorageAudit(BaseModel):
    records: int = Field(description="Records in the database that name a stored object")
    objects: int = Field(description="Distinct objects behind those records")
    missing: int = Field(description="Objects the store does not hold")
    corrupt: int = Field(description="Objects whose content no longer matches its digest")
    checksums_read: bool = Field(description="Whether each object's content was read and hashed")
    broken: list[BrokenObject] = Field(description="One entry per broken object, worst first")

    @property
    def sound(self) -> bool:
        return not self.broken


def _named_objects(session: Session) -> dict[str, list[tuple[ObjectKind, str, str]]]:
    named: dict[str, list[tuple[ObjectKind, str, str]]] = {}
    for key, name, version in session.execute(
        select(DatasetFile.storage_key, DatasetFile.name, DatasetFile.dataset_version_id)
    ).all():
        named.setdefault(key, []).append(("dataset file", name, f"dataset version {version}"))
    for identifier, kind, report, tables in session.execute(
        select(AnalysisRun.id, AnalysisRun.kind, AnalysisRun.report_key, AnalysisRun.table_keys)
    ).all():
        owner = f"{kind} run {identifier}"
        if report:
            named.setdefault(report, []).append(("report", "report.md", owner))
        for name, key in (tables or {}).items():
            named.setdefault(key, []).append(("table", f"{name}.csv", owner))
    for key, name, run in session.execute(
        select(ModelRecord.storage_key, ModelRecord.name, ModelRecord.run_id)
    ).all():
        named.setdefault(key, []).append(("model", name, f"run {run}"))
    return named


def audit_storage(
    session: Session, store: LocalObjectStore, *, read_checksums: bool = True
) -> StorageAudit:
    """Every stored object the database names, checked once however many records name it."""
    named = _named_objects(session)
    broken: list[BrokenObject] = []
    missing = 0
    corrupt = 0
    for key, owners in named.items():
        try:
            if read_checksums:
                store.verified_path(key)
            else:
                store.existing_path(key)
        except StorageError as error:
            gone = "missing" in error.message
            missing += int(gone)
            corrupt += int(not gone)
            kind, name, owner = owners[0]
            broken.append(
                BrokenObject(
                    kind=kind,
                    name=name,
                    owner=owner,
                    key=key,
                    problem="missing" if gone else "wrong content",
                    named_by=len(owners),
                )
            )
    broken.sort(key=lambda item: (item.problem != "wrong content", item.kind, item.owner))
    return StorageAudit(
        records=sum(len(owners) for owners in named.values()),
        objects=len(named),
        missing=missing,
        corrupt=corrupt,
        checksums_read=read_checksums,
        broken=broken,
    )


class UnreadableResult(BaseModel):
    run: str = Field(description="The run whose stored result no longer fits its schema")
    kind: str = Field(description="The analysis kind, which decides the schema")
    written: str = Field(description="When the run was stored")
    problem: str = Field(description="The first thing the schema objected to")


class ResultAudit(BaseModel):
    results: int = Field(description="Stored results checked")
    unreadable: list[UnreadableResult] = Field(description="Oldest first")
    unknown_kinds: list[str] = Field(description="Kinds stored here that no engine answers for")


def audit_results(session: Session) -> ResultAudit:
    """Every stored result read back through the schema its engine declares.

    A result stored before a field existed cannot be read by today's code. That is not a fault,
    but a reader deserves to know which runs it applies to.
    """
    rows = session.execute(
        select(AnalysisRun.id, AnalysisRun.kind, AnalysisRun.created_at)
        .where(AnalysisRun.result.is_not(None))
        .order_by(AnalysisRun.created_at)
    ).all()
    unreadable: list[UnreadableResult] = []
    unknown: set[str] = set()
    checked = 0
    for identifier, kind, written in rows:
        engine = ENGINES.get(kind)
        if engine is None:
            unknown.add(kind)
            continue
        run = session.get(AnalysisRun, identifier)
        if run is None or run.result is None:
            continue
        checked += 1
        try:
            engine.result_type.model_validate(run.result)
        except ValidationError as error:
            first = error.errors()[0]
            unreadable.append(
                UnreadableResult(
                    run=str(identifier),
                    kind=kind,
                    written=f"{written:%Y-%m-%d %H:%M}",
                    problem=f"{'.'.join(str(part) for part in first['loc'])}: {first['msg']}",
                )
            )
    return ResultAudit(results=checked, unreadable=unreadable, unknown_kinds=sorted(unknown))
