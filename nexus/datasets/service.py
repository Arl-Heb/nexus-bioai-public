"""Dataset registration and lookup."""

import hashlib
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from nexus import __version__
from nexus.core.audit import record_event
from nexus.core.errors import (
    ConflictError,
    InvalidInputError,
    NexusError,
    NotFoundError,
    QuotaExceededError,
)
from nexus.core.storage import LocalObjectStore, StagedFile
from nexus.datasets.checks import DatasetCheck
from nexus.datasets.compounds import check_compounds
from nexus.datasets.expression import check_expression
from nexus.datasets.images import validate_images
from nexus.datasets.manifest import DatasetManifest, Modality
from nexus.datasets.models import (
    Dataset,
    DatasetFile,
    DatasetVersion,
    IngestionJob,
    IngestionStatus,
)
from nexus.datasets.profiles import check_profiles
from nexus.datasets.records import check_records
from nexus.datasets.sequences import check_sequences
from nexus.datasets.structures import check_structures

logger = logging.getLogger(__name__)

Validator = Callable[[DatasetManifest, Mapping[str, Path]], DatasetCheck[Any, Any]]
_VALIDATORS: dict[Modality, Validator] = {
    Modality.TRANSCRIPTOMICS: check_expression,
    Modality.PROTEIN: check_sequences,
    Modality.STRUCTURE: check_structures,
    Modality.MICROBIOME: check_expression,
    Modality.COMPOUND: check_compounds,
    Modality.IMAGING: validate_images,
    Modality.LITERATURE: check_records,
    Modality.PROFILE: check_profiles,
}


def register_dataset(
    session: Session,
    store: LocalObjectStore,
    manifest: DatasetManifest,
    uploads: Mapping[str, BinaryIO],
    max_file_bytes: int,
    *,
    new_version: bool = False,
    quota_bytes: int = 0,
) -> IngestionJob:
    """Validate, store, and log the attempt. All data comes in through here.

    `uploads` maps the manifest's file names to open binary streams. Raises NexusError if refused.
    """
    job = IngestionJob(dataset_slug=manifest.dataset_id, status="running", issues=[])
    session.add(job)
    session.commit()
    try:
        version = _ingest(
            session, store, manifest, uploads, max_file_bytes, new_version, quota_bytes
        )
        job.issues = version.issues
        job.dataset_version_id = version.id
        _finish(session, job, "succeeded")
    except NexusError as error:
        session.rollback()
        job.issues = error.details
        job.error = error.message
        _finish(session, job, "rejected")
        raise
    except Exception:
        session.rollback()
        job.error = "Internal error; see the server log"
        _finish(session, job, "failed")
        raise
    logger.info("dataset registered", extra={"dataset": manifest.dataset_id, "job_id": job.id})
    return job


def _finish(session: Session, job: IngestionJob, status: IngestionStatus) -> None:
    job.status = status
    job.finished_at = datetime.now(UTC)
    session.commit()


def _ingest(
    session: Session,
    store: LocalObjectStore,
    manifest: DatasetManifest,
    uploads: Mapping[str, BinaryIO],
    max_file_bytes: int,
    new_version: bool,
    quota_bytes: int,
) -> DatasetVersion:
    validate = _VALIDATORS.get(manifest.biology.modality)
    if validate is None:
        raise InvalidInputError(
            f"No validator exists yet for {manifest.biology.modality} data, so it is refused"
        )
    expected = {file.name for file in manifest.files}
    if expected != set(uploads):
        raise InvalidInputError(
            "The uploaded files do not match the manifest",
            [{"missing": sorted(expected - set(uploads))}],
        )
    # Validation can take a while, so it finishes before any row is locked.
    with store.staging_directory() as directory:
        staged = _stage(store, directory, manifest, uploads, max_file_bytes)
        paths = {name: item.path for name, item in staged.items()}
        _check_quota(session, staged.values(), quota_bytes)
        check = validate(manifest, paths)
        if check.errors:
            raise InvalidInputError(
                "The dataset failed validation", [issue.model_dump() for issue in check.issues]
            )
        dataset = _find_or_create(session, manifest, new_version)
        return _add_version(session, store, dataset, manifest, staged, check)


def stored_bytes(session: Session) -> int:
    """Shared content counts once."""
    distinct = select(DatasetFile.storage_key, DatasetFile.size_bytes).distinct().subquery()
    total = session.scalar(select(func.coalesce(func.sum(distinct.c.size_bytes), 0)))
    return int(total or 0)


def _check_quota(session: Session, staged: Iterable[StagedFile], quota_bytes: int) -> None:
    """Runs before anything is stored. Content we already have is free."""
    if not quota_bytes:
        return
    sizes = {item.sha256: item.size_bytes for item in staged}
    known = set(
        session.scalars(select(DatasetFile.sha256).where(DatasetFile.sha256.in_(sizes)).distinct())
    )
    incoming = sum(size for digest, size in sizes.items() if digest not in known)
    used = stored_bytes(session)
    if used + incoming > quota_bytes:
        raise QuotaExceededError(
            f"Storage holds {used} bytes of a {quota_bytes}-byte ceiling, and this dataset adds "
            f"{incoming}. Raise STORAGE_QUOTA_BYTES or remove data that is no longer needed."
        )


def _stage(
    store: LocalObjectStore,
    directory: Path,
    manifest: DatasetManifest,
    uploads: Mapping[str, BinaryIO],
    max_file_bytes: int,
) -> dict[str, StagedFile]:
    staged = {}
    for file in manifest.files:
        staged[file.name] = store.stage(uploads[file.name], directory, max_file_bytes)
        if file.sha256 is not None and file.sha256 != staged[file.name].sha256:
            raise InvalidInputError(f"{file.name} does not match the checksum in the manifest")
    return staged


def _find_or_create(session: Session, manifest: DatasetManifest, new_version: bool) -> Dataset:
    # Locking the dataset row serialises concurrent requests for the next version number.
    query = select(Dataset).where(Dataset.slug == manifest.dataset_id).with_for_update()
    dataset = session.scalar(query)
    biology = manifest.biology
    if new_version:
        if dataset is None:
            raise NotFoundError(f"Dataset {manifest.dataset_id!r} does not exist")
        if (dataset.organism, dataset.modality) != (biology.organism, biology.modality):
            raise InvalidInputError("A new version must keep the dataset's organism and modality")
        return dataset
    already_exists = ConflictError(
        f"Dataset {manifest.dataset_id!r} already exists; register a new version instead"
    )
    if dataset is not None:
        raise already_exists
    dataset = Dataset(
        slug=manifest.dataset_id,
        name=manifest.name,
        description=manifest.description,
        modality=biology.modality,
        organism=biology.organism,
        source_repository=manifest.source.repository,
    )
    session.add(dataset)
    try:
        session.flush()
    except IntegrityError:
        # Another request created the same dataset after the query above.
        raise already_exists from None
    return dataset


def _content_checksum(staged: Mapping[str, StagedFile], manifest: DatasetManifest) -> str:
    lines = sorted(f"{file.role}:{staged[file.name].sha256}" for file in manifest.files)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _add_version(
    session: Session,
    store: LocalObjectStore,
    dataset: Dataset,
    manifest: DatasetManifest,
    staged: Mapping[str, StagedFile],
    check: DatasetCheck[Any, Any],
) -> DatasetVersion:
    content = _content_checksum(staged, manifest)
    earlier = session.execute(
        select(DatasetVersion.version, DatasetVersion.content_sha256).where(
            DatasetVersion.dataset_id == dataset.id
        )
    ).all()
    for number, checksum in earlier:
        if checksum == content:
            raise ConflictError(f"The files are identical to version {number}")
    version = DatasetVersion(
        dataset_id=dataset.id,
        version=max((number for number, _ in earlier), default=0) + 1,
        content_sha256=content,
        manifest=manifest.model_dump(mode="json"),
        summary=check.summary.model_dump() if check.summary else {},
        issues=[issue.model_dump() for issue in check.issues],
        pipeline_version=__version__,
        files=[],
    )
    for file in manifest.files:
        stored = store.promote(staged[file.name])
        version.files.append(
            DatasetFile(
                name=file.name,
                role=file.role,
                storage_key=stored.key,
                sha256=stored.sha256,
                size_bytes=stored.size_bytes,
            )
        )
    session.add(version)
    record_event(session, "dataset_version.registered", version, content_sha256=content)
    return version


def list_datasets(
    session: Session,
    *,
    search: str | None = None,
    modality: Modality | None = None,
    organism: str | None = None,
    repository: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[Sequence[Dataset], int]:
    """One page, newest first, and the total."""
    query = select(Dataset)
    if search:
        query = query.where(
            Dataset.name.icontains(search, autoescape=True)
            | Dataset.slug.icontains(search, autoescape=True)
        )
    if modality:
        query = query.where(Dataset.modality == modality)
    if organism:
        query = query.where(func.lower(Dataset.organism) == organism.lower())
    if repository:
        query = query.where(func.lower(Dataset.source_repository) == repository.lower())
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    page = (
        query.options(selectinload(Dataset.versions))
        .order_by(Dataset.created_at.desc(), Dataset.id)
        .limit(limit)
        .offset(offset)
    )
    return session.scalars(page).all(), total


def get_dataset(session: Session, slug: str) -> Dataset:
    query = (
        select(Dataset)
        .where(Dataset.slug == slug)
        .options(selectinload(Dataset.versions).selectinload(DatasetVersion.files))
    )
    dataset = session.scalar(query)
    if dataset is None:
        raise NotFoundError(f"Dataset {slug!r} does not exist")
    return dataset


def get_version(session: Session, version_id: UUID) -> DatasetVersion:
    version = session.get(DatasetVersion, version_id)
    if version is None:
        raise NotFoundError(f"Dataset version {version_id} does not exist")
    return version


def get_ingestion_job(session: Session, job_id: UUID) -> IngestionJob:
    job = session.get(IngestionJob, job_id)
    if job is None:
        raise NotFoundError(f"Ingestion job {job_id} does not exist")
    return job


def list_ingestion_jobs(
    session: Session, slug: str | None, limit: int, offset: int
) -> tuple[Sequence[IngestionJob], int]:
    query = select(IngestionJob)
    if slug:
        query = query.where(IngestionJob.dataset_slug == slug)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    page = query.order_by(IngestionJob.created_at.desc(), IngestionJob.id)
    return session.scalars(page.limit(limit).offset(offset)).all(), total


def verified_files(store: LocalObjectStore, version: DatasetVersion) -> dict[str, Path]:
    """Files by name, checksums re-checked. By name because structure datasets have many files in
    one role.
    """
    return {file.name: store.verified_path(file.storage_key) for file in version.files}
