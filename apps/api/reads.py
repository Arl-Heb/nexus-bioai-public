"""Log reads, if AUDIT_READS is on."""

from typing import Any

from sqlalchemy.orm import Session

from nexus.core.audit import record_read
from nexus.core.config import Settings
from nexus.core.database import Entity


def note_read(
    session: Session,
    settings: Settings,
    action: str,
    entity: Entity,
    **details: Any,  # noqa: ANN401
) -> None:
    """One row per read. Off by default; only useful when people share an install."""
    if not settings.audit_reads:
        return
    record_read(session, action, entity, **details)
