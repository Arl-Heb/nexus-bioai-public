from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import DateTime, Engine, MetaData, create_engine, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from nexus.core.config import Settings

# The schema revision this code needs. A test keeps it equal to Alembic's head.
SCHEMA_REVISION = "0010"

SessionFactory = sessionmaker[Session]


class Base(DeclarativeBase):
    """Fixed constraint names, so migrations are predictable."""

    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )
    type_annotation_map = {  # noqa: RUF012 - SQLAlchemy reads this as a class attribute
        datetime: DateTime(timezone=True),
        dict[str, Any]: JSONB(none_as_null=True),
        list[dict[str, Any]]: JSONB(none_as_null=True),
        dict[str, str]: JSONB(none_as_null=True),
    }


class Entity(Base):
    __abstract__ = True

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    # clock_timestamp, unlike now(), differs between rows of one transaction.
    created_at: Mapped[datetime] = mapped_column(server_default=func.clock_timestamp())


def create_database_engine(settings: Settings) -> Engine:
    """Doesn't connect until it's first used."""
    return create_engine(
        settings.sqlalchemy_url,
        pool_size=settings.database_pool_size,
        pool_pre_ping=True,
        # Keep bound values, which may be research data, out of error messages.
        hide_parameters=True,
        connect_args={"connect_timeout": settings.database_connect_timeout_seconds},
    )


def create_session_factory(engine: Engine) -> SessionFactory:
    return sessionmaker(engine, expire_on_commit=False)


def current_schema_revision(session: Session) -> str | None:
    """None if the database was never migrated."""
    if session.scalar(text("SELECT to_regclass('alembic_version')")) is None:
        return None
    revision: str | None = session.scalar(text("SELECT version_num FROM alembic_version"))
    return revision
