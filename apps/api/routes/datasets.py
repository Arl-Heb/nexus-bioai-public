from typing import Annotated, BinaryIO
from uuid import UUID

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy.orm import Session

from apps.api.dependencies import (
    Limit,
    Offset,
    Reader,
    SessionDependency,
    SettingsDependency,
    StoreDependency,
    Writer,
)
from apps.api.reads import note_read
from apps.api.schemas import DatasetDetail, DatasetSummary, IngestionJobRead, Page
from nexus.core.config import Settings
from nexus.core.errors import InvalidInputError
from nexus.core.storage import LocalObjectStore
from nexus.datasets import service
from nexus.datasets.manifest import DatasetManifest, Modality

router = APIRouter(tags=["datasets"])

ManifestForm = Annotated[str, Form(description="The dataset manifest as JSON", max_length=200_000)]
DataFiles = Annotated[list[UploadFile], File(description="One file per entry in the manifest")]


def _parse_manifest(text: str) -> DatasetManifest:
    try:
        return DatasetManifest.model_validate_json(text)
    except ValidationError as error:
        raise RequestValidationError(
            [{**item, "loc": ("manifest", *item["loc"])} for item in error.errors()]
        ) from None


def _by_name(files: list[UploadFile]) -> dict[str, BinaryIO]:
    uploads = {file.filename or "": file.file for file in files}
    if len(uploads) != len(files):
        raise InvalidInputError("Uploaded files must have different names")
    return uploads


def _register(
    session: Session,
    store: LocalObjectStore,
    settings: Settings,
    manifest: DatasetManifest,
    files: list[UploadFile],
    *,
    new_version: bool,
) -> IngestionJobRead:
    job = service.register_dataset(
        session,
        store,
        manifest,
        _by_name(files),
        settings.max_upload_bytes,
        new_version=new_version,
        quota_bytes=settings.storage_quota_bytes,
    )
    return IngestionJobRead.model_validate(job)


@router.post("/datasets", status_code=201)
def register_dataset(
    manifest: ManifestForm,
    files: DataFiles,
    session: SessionDependency,
    store: StoreDependency,
    settings: SettingsDependency,
    principal: Writer,
) -> IngestionJobRead:
    """Validate and register a new dataset as version 1."""
    parsed = _parse_manifest(manifest)
    return _register(session, store, settings, parsed, files, new_version=False)


@router.post("/datasets/{slug}/versions", status_code=201)
def register_version(
    slug: str,
    manifest: ManifestForm,
    files: DataFiles,
    session: SessionDependency,
    store: StoreDependency,
    settings: SettingsDependency,
    principal: Writer,
) -> IngestionJobRead:
    """Add an immutable version to an existing dataset. Earlier versions stay available."""
    parsed = _parse_manifest(manifest)
    if parsed.dataset_id != slug:
        raise InvalidInputError("The manifest's dataset_id does not match the URL")
    return _register(session, store, settings, parsed, files, new_version=True)


@router.get("/datasets")
def list_datasets(
    session: SessionDependency,
    principal: Reader,
    search: Annotated[
        str | None, Query(description="Words to look for in the name and description")
    ] = None,
    modality: Annotated[Modality | None, Query(description="Kind of measurement")] = None,
    organism: Annotated[str | None, Query(description="Organism, as the manifest names it")] = None,
    repository: Annotated[
        str | None, Query(description="Where the data came from, such as geo or synthetic")
    ] = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> Page[DatasetSummary]:
    datasets, total = service.list_datasets(
        session,
        search=search,
        modality=modality,
        organism=organism,
        repository=repository,
        limit=limit,
        offset=offset,
    )
    return Page(items=[DatasetSummary.model_validate(item) for item in datasets], total=total)


@router.get("/datasets/{slug}")
def get_dataset(
    slug: str,
    session: SessionDependency,
    settings: SettingsDependency,
    principal: Reader,
) -> DatasetDetail:
    """Return a dataset with the manifest, checksums and validation outcome of every version."""
    dataset = service.get_dataset(session, slug)
    note_read(session, settings, "dataset.read", dataset, slug=slug)
    return DatasetDetail.model_validate(dataset)


@router.get("/ingestion-jobs")
def list_ingestion_jobs(
    session: SessionDependency,
    principal: Reader,
    dataset: Annotated[
        str | None, Query(description="Only the attempts to register this dataset id")
    ] = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> Page[IngestionJobRead]:
    """List registration attempts, including rejected ones with the reasons."""
    jobs, total = service.list_ingestion_jobs(session, dataset, limit, offset)
    return Page(items=[IngestionJobRead.model_validate(job) for job in jobs], total=total)


@router.get("/ingestion-jobs/{job_id}")
def get_ingestion_job(
    job_id: UUID, session: SessionDependency, principal: Reader
) -> IngestionJobRead:
    return IngestionJobRead.model_validate(service.get_ingestion_job(session, job_id))
