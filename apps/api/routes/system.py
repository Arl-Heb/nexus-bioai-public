"""Health, readiness and hardware information."""

from fastapi import APIRouter, HTTPException

from apps.api.dependencies import Reader, SessionDependency, SettingsDependency
from apps.api.schemas import Health, Readiness, StorageUsage
from nexus import __version__
from nexus.core.compute import ComputeReport, inspect_compute
from nexus.core.database import SCHEMA_REVISION, current_schema_revision
from nexus.datasets.service import stored_bytes

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> Health:
    """Report that the process is alive. Does not touch the database.

    This and ``/ready`` are the only endpoints that need no API key: a load balancer or an
    orchestrator has to reach them, and neither says anything about the research data.
    """
    return Health(status="ok", version=__version__)


@router.get("/ready")
def ready(session: SessionDependency) -> Readiness:
    """Report whether the database is reachable and has the schema this version needs."""
    revision = current_schema_revision(session)
    if revision != SCHEMA_REVISION:
        raise HTTPException(
            503,
            f"The database schema is at {revision or 'no revision'}, but {SCHEMA_REVISION} is "
            "needed. Run: alembic upgrade head",
        )
    return Readiness(status="ready", schema_revision=revision)


@router.get("/system/compute")
def compute(settings: SettingsDependency, principal: Reader) -> ComputeReport:
    """Describe the CPU, memory and GPU found on this machine."""
    return inspect_compute(settings.enable_gpu)


@router.get("/system/storage")
def storage(
    session: SessionDependency, settings: SettingsDependency, principal: Reader
) -> StorageUsage:
    """Report how much of the storage ceiling the registered datasets use."""
    used = stored_bytes(session)
    quota = settings.storage_quota_bytes
    return StorageUsage(
        used_bytes=used,
        quota_bytes=quota or None,
        remaining_bytes=max(0, quota - used) if quota else None,
    )
