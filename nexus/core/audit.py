"""Append-only log of who changed (and optionally read) what.

The key sits in a context variable because the CLI and worker use the same services and have no key.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from uuid import UUID

from sqlalchemy import ForeignKey, Index, String
from sqlalchemy.orm import Mapped, Session, mapped_column

from nexus.core.database import Entity
from nexus.core.logging import current_request_id

_actor: ContextVar[UUID | None] = ContextVar("audit_actor", default=None)


@contextmanager
def acting_as(api_key_id: UUID | None) -> Iterator[None]:
    """Every audit event in the block gets this key."""
    token = _actor.set(api_key_id)
    try:
        yield
    finally:
        _actor.reset(token)


def current_actor() -> UUID | None:
    return _actor.get()


class AuditEvent(Entity):
    __tablename__ = "audit_events"
    __table_args__ = (Index(None, "entity_type", "entity_id"),)

    action: Mapped[str] = mapped_column(String(100))
    entity_type: Mapped[str] = mapped_column(String(50))
    entity_id: Mapped[UUID]
    request_id: Mapped[str | None] = mapped_column(String(64))
    # Null for work done by the command line or the worker, which carry no key.
    actor_api_key_id: Mapped[UUID | None] = mapped_column(ForeignKey("api_keys.id"), index=True)
    details: Mapped[dict[str, Any]]


def record_event(session: Session, action: str, entity: Entity, **details: Any) -> None:  # noqa: ANN401
    """Joins the caller's transaction, so both commit or neither does."""
    session.flush()
    session.add(
        AuditEvent(
            action=action,
            entity_type=entity.__tablename__,
            entity_id=entity.id,
            request_id=current_request_id(),
            actor_api_key_id=current_actor(),
            details=details,
        )
    )


def record_read(session: Session, action: str, entity: Entity, **details: Any) -> None:  # noqa: ANN401
    """Commits by itself. Doesn't check `audit_reads`; the route does."""
    record_event(session, action, entity, **details)
    session.commit()
