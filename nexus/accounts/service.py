"""API keys.

Plain SHA-256 is fine here: the token is 32 random bytes, not a password someone picked. It's shown
once and never stored.
"""

import hashlib
import secrets
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from nexus.accounts.models import ROLES, ApiKey, ProjectGrant, Role
from nexus.core.audit import record_event
from nexus.core.errors import ConflictError, NotFoundError
from nexus.projects.service import get_project

PREFIX = "nxs_"
_TOKEN_BYTES = 32


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_key(
    session: Session,
    name: str,
    role: Role,
    *,
    expires_in_days: int | None = None,
    project_ids: Sequence[UUID] = (),
) -> tuple[ApiKey, str]:
    """The token can't be retrieved again."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {', '.join(ROLES)}")
    token = PREFIX + secrets.token_urlsafe(_TOKEN_BYTES)
    key = ApiKey(
        name=name,
        token_hash=hash_token(token),
        role=role,
        expires_at=(
            datetime.now(UTC) + timedelta(days=expires_in_days) if expires_in_days else None
        ),
    )
    session.add(key)
    try:
        session.flush()
    except IntegrityError as error:
        session.rollback()
        raise ConflictError(f"An API key named {name!r} already exists") from error
    for project_id in project_ids:
        grant_project(session, key, project_id)
    record_event(session, "api_key.created", key, name=name, role=role)
    session.commit()
    return key, token


def grant_project(session: Session, key: ApiKey, project_id: UUID) -> None:
    """Granting twice is fine."""
    project = get_project(session, project_id)
    existing = session.scalar(
        select(ProjectGrant).where(
            ProjectGrant.api_key_id == key.id, ProjectGrant.project_id == project.id
        )
    )
    if existing is not None:
        return
    grant = ProjectGrant(api_key_id=key.id, project_id=project.id)
    session.add(grant)
    session.flush()
    record_event(session, "api_key.granted", key, project_id=str(project.id))


def get_key(session: Session, key_id: UUID) -> ApiKey:
    key = session.get(ApiKey, key_id)
    if key is None:
        raise NotFoundError(f"No API key with id {key_id}")
    return key


def revoke_key(session: Session, key_id: UUID) -> ApiKey:
    """The row stays, so the audit log still names it."""
    key = get_key(session, key_id)
    if key.revoked_at is None:
        key.revoked_at = datetime.now(UTC)
        record_event(session, "api_key.revoked", key, name=key.name)
        session.commit()
    return key


def list_keys(session: Session) -> list[ApiKey]:
    return list(session.scalars(select(ApiKey).order_by(ApiKey.created_at)))


def granted_projects(session: Session, key: ApiKey) -> list[UUID]:
    return list(
        session.scalars(select(ProjectGrant.project_id).where(ProjectGrant.api_key_id == key.id))
    )


def authenticate(session: Session, token: str) -> ApiKey | None:
    """None if the token is unknown, revoked or expired. Looked up by hash, so the token never
    reaches a log or an error.
    """
    key = session.scalar(select(ApiKey).where(ApiKey.token_hash == hash_token(token)))
    if key is None or key.revoked_at is not None:
        return None
    if key.expires_at is not None and key.expires_at <= datetime.now(UTC):
        return None
    key.last_used_at = datetime.now(UTC)
    session.commit()
    return key
