from collections.abc import Iterator

import pytest
from alembic import command
from alembic.script import ScriptDirectory
from pydantic import SecretStr
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from nexus.core.config import Settings
from nexus.core.database import SCHEMA_REVISION, Base, create_database_engine
from nexus.projects.service import create_project
from tests.conftest import alembic_config

pytestmark = pytest.mark.integration


def test_expected_revision_is_the_latest_migration(settings: Settings) -> None:
    script = ScriptDirectory.from_config(alembic_config(settings))
    assert script.get_current_head() == SCHEMA_REVISION


def test_migrations_match_the_models(settings: Settings) -> None:
    command.check(alembic_config(settings))


@pytest.fixture
def scratch(database_url: str, engine: Engine) -> Iterator[Settings]:
    """A second empty database, for migrating down and up again."""
    name = "scratch_" + database_url.rsplit("_", 1)[1]
    admin = engine.execution_options(isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    yield Settings(database_url=SecretStr(database_url.rsplit("/", 1)[0] + f"/{name}"))
    with admin.connect() as connection:
        connection.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))


def test_migrations_can_be_reversed_and_repeated(scratch: Settings) -> None:
    config = alembic_config(scratch)
    command.upgrade(config, "head")
    command.downgrade(config, "base")
    engine = create_database_engine(scratch)
    assert inspect(engine).get_table_names() == ["alembic_version"]
    command.upgrade(config, "head")
    assert set(Base.metadata.tables) < set(inspect(engine).get_table_names())
    engine.dispose()


@pytest.mark.parametrize("statement", ["UPDATE audit_events SET action = 'x'",
                                       "DELETE FROM audit_events"])  # fmt: skip
def test_audit_log_is_append_only(session: Session, statement: str) -> None:
    create_project(session, "p")
    with pytest.raises(IntegrityError, match="immutable"):
        session.execute(text(statement))
