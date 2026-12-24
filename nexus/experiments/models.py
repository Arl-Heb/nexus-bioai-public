"""Runs (which are also the job queue) and models."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from nexus.core.database import Entity
from nexus.datasets.models import DatasetVersion

RunStatus = Literal["queued", "running", "succeeded", "failed"]


class AnalysisRun(Entity):
    __tablename__ = "analysis_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')", name="status_known"
        ),
        Index(None, "status", "created_at"),
        Index("ix_analysis_runs_updated_at", "updated_at"),
    )

    project_id: Mapped[UUID] = mapped_column(ForeignKey("projects.id"), index=True)
    dataset_version_id: Mapped[UUID] = mapped_column(ForeignKey("dataset_versions.id"), index=True)
    rerun_of_id: Mapped[UUID | None] = mapped_column(ForeignKey("analysis_runs.id"))
    kind: Mapped[str] = mapped_column(String(100))
    status: Mapped[RunStatus] = mapped_column(String(20), default="queued")
    stage: Mapped[str | None] = mapped_column(String(100))
    config: Mapped[dict[str, Any]]
    provenance: Mapped[dict[str, Any] | None]
    # Several megabytes for genome-wide data, so it is loaded only when it is used.
    result: Mapped[dict[str, Any] | None] = mapped_column(deferred=True)
    report_key: Mapped[str | None] = mapped_column(String(100))
    # Name -> object-storage key for the full tables behind the result, such as every tested
    # feature of a differential analysis. The result holds a summary; these hold all of it.
    table_keys: Mapped[dict[str, str]] = mapped_column(default=dict, server_default="{}")
    error: Mapped[dict[str, Any] | None]
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    # Set by SQLAlchemy on every update, stages included. Hand-written SQL won't touch it.
    updated_at: Mapped[datetime] = mapped_column(
        server_default=func.clock_timestamp(), onupdate=func.clock_timestamp()
    )

    dataset_version: Mapped[DatasetVersion] = relationship()
    models: Mapped[list["ModelRecord"]] = relationship(order_by="ModelRecord.name")

    @property
    def tables(self) -> list[str]:
        """Names of the tables this run wrote."""
        return sorted(self.table_keys or {})


class ModelRecord(Entity):
    """The model itself is in object storage."""

    __tablename__ = "models"
    __table_args__ = (UniqueConstraint("run_id", "name"),)

    run_id: Mapped[UUID] = mapped_column(ForeignKey("analysis_runs.id"))
    name: Mapped[str] = mapped_column(String(100))
    is_primary: Mapped[bool]
    context: Mapped[dict[str, Any]] = mapped_column(deferred=True)
    metrics: Mapped[dict[str, Any]]
    storage_key: Mapped[str] = mapped_column(String(100))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
