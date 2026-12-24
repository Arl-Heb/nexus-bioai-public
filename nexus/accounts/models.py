"""API keys, and which projects each key may reach."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from sqlalchemy import ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from nexus.core.database import Entity

# What a key may do. A reader only reads; a writer registers data and submits runs; an
# administrator also manages keys. The roles are ordered, so a writer can do what a reader can.
Role = Literal["reader", "writer", "admin"]
ROLES: tuple[Role, ...] = ("reader", "writer", "admin")


class ApiKey(Entity):
    __tablename__ = "api_keys"

    name: Mapped[str] = mapped_column(String(100), unique=True)
    # The SHA-256 of the token. The token itself is shown once, when the key is created, and is
    # never stored: a lost token is replaced, not recovered.
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    role: Mapped[Role] = mapped_column(String(20))
    # A key with no grant reaches no project, unless it is an administrator's.
    expires_at: Mapped[datetime | None]
    revoked_at: Mapped[datetime | None]
    last_used_at: Mapped[datetime | None]


class ProjectGrant(Entity):
    __tablename__ = "project_grants"
    __table_args__ = (UniqueConstraint("api_key_id", "project_id"),)

    api_key_id: Mapped[UUID] = mapped_column(ForeignKey("api_keys.id"), index=True)
    project_id: Mapped[UUID] = mapped_column(ForeignKey("projects.id"), index=True)
