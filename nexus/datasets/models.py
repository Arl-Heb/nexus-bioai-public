"""Dataset catalogue tables. A PostgreSQL trigger makes versions and files immutable."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import BigInteger, CheckConstraint, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from nexus.core.database import Entity
from nexus.datasets.manifest import DatasetManifest


class Dataset(Entity):
    __tablename__ = "datasets"

    slug: Mapped[str] = mapped_column(String(100), unique=True)
    name: Mapped[str] = mapped_column(String(500))
    description: Mapped[str] = mapped_column(Text)
    modality: Mapped[str] = mapped_column(String(50), index=True)
    organism: Mapped[str] = mapped_column(String(500))
    source_repository: Mapped[str] = mapped_column(String(500))

    versions: Mapped[list["DatasetVersion"]] = relationship(
        back_populates="dataset", order_by="DatasetVersion.version"
    )


class DatasetVersion(Entity):
    """Never changes once it's written."""

    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint("dataset_id", "version"),
        UniqueConstraint("dataset_id", "content_sha256"),
        CheckConstraint("version > 0", name="version_positive"),
    )

    dataset_id: Mapped[UUID] = mapped_column(ForeignKey("datasets.id"))
    version: Mapped[int]
    content_sha256: Mapped[str] = mapped_column(String(64))
    manifest: Mapped[dict[str, Any]]
    summary: Mapped[dict[str, Any]]
    issues: Mapped[list[dict[str, Any]]]
    pipeline_version: Mapped[str] = mapped_column(String(50))

    dataset: Mapped[Dataset] = relationship(back_populates="versions")
    files: Mapped[list["DatasetFile"]] = relationship(order_by="DatasetFile.role")

    @property
    def parsed_manifest(self) -> DatasetManifest:
        return DatasetManifest.model_validate(self.manifest)


class DatasetFile(Entity):
    __tablename__ = "dataset_files"
    __table_args__ = (UniqueConstraint("dataset_version_id", "name"),)

    dataset_version_id: Mapped[UUID] = mapped_column(ForeignKey("dataset_versions.id"))
    name: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(50))
    storage_key: Mapped[str] = mapped_column(String(100))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(BigInteger)


IngestionStatus = Literal["running", "succeeded", "rejected", "failed"]


class IngestionJob(Entity):
    """Kept even when the data was rejected."""

    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'succeeded', 'rejected', 'failed')", name="status_known"
        ),
    )

    dataset_slug: Mapped[str] = mapped_column(String(100), index=True)
    status: Mapped[IngestionStatus] = mapped_column(String(20))
    issues: Mapped[list[dict[str, Any]]]
    error: Mapped[str | None] = mapped_column(Text)
    dataset_version_id: Mapped[UUID | None] = mapped_column(ForeignKey("dataset_versions.id"))
    finished_at: Mapped[datetime | None]
