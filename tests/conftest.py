"""Shared fixtures. Database tests use a temporary database that is dropped afterwards."""

import os
from collections.abc import Callable, Iterator
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from apps.api.main import create_app
from nexus.accounts.service import create_key
from nexus.core.config import Settings
from nexus.core.database import Base, create_database_engine, create_session_factory
from nexus.core.storage import LocalObjectStore
from nexus.datasets.synthetic import (
    MATRIX_NAME,
    METADATA_NAME,
    SyntheticConfig,
    SyntheticDataset,
    generate,
)
from nexus.engines.base import EngineInputs

ROOT = Path(__file__).resolve().parents[1]

InputsFactory = Callable[[SyntheticDataset], EngineInputs]


def alembic_config(settings: Settings) -> Config:
    config = Config(ROOT / "alembic.ini")
    config.attributes["settings"] = settings
    return config


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    """Create an empty database next to the configured one, so that no real data is touched."""
    server = Settings().sqlalchemy_url
    admin = create_engine(server, isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 3})
    name = f"nexus_test_{uuid4().hex[:12]}"
    try:
        with admin.connect() as connection:
            connection.execute(text(f'CREATE DATABASE "{name}"'))
    except OperationalError:
        if os.environ.get("NEXUS_REQUIRE_DATABASE"):
            raise
        pytest.skip("PostgreSQL is not reachable; start it with: docker compose up -d --wait")
    try:
        yield server.set(database=name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture(scope="session")
def migrated_url(database_url: str) -> str:
    settings = Settings(database_url=SecretStr(database_url))
    command.upgrade(alembic_config(settings), "head")
    return database_url


@pytest.fixture
def settings(migrated_url: str, tmp_path: Path) -> Settings:
    return Settings(
        app_env="test",
        database_url=SecretStr(migrated_url),
        object_storage_path=tmp_path / "objects",
        max_upload_bytes=2_000_000,
        allowed_hosts=["testserver"],
        cors_origins=["http://frontend.example"],
        ml_n_jobs=1,
    )


@pytest.fixture
def engine(settings: Settings) -> Iterator[Engine]:
    engine = create_database_engine(settings)
    tables = ", ".join(Base.metadata.tables)
    with engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {tables}"))
    yield engine
    engine.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    with create_session_factory(engine)() as session:
        yield session


@pytest.fixture
def store(settings: Settings) -> LocalObjectStore:
    return LocalObjectStore(settings.object_storage_path)


@pytest.fixture
def admin_token(engine: Engine) -> str:
    """An administrator's key, which reaches every project. Most tests use this one."""
    with create_session_factory(engine)() as session:
        _, token = create_key(session, "tests-admin", "admin")
    return token


@pytest.fixture
def anonymous_client(settings: Settings, engine: Engine) -> Iterator[TestClient]:
    """A client with no credential, for checking that endpoints refuse one."""
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def client(anonymous_client: TestClient, admin_token: str) -> TestClient:
    anonymous_client.headers["Authorization"] = f"Bearer {admin_token}"
    return anonymous_client


@pytest.fixture
def engine_inputs(tmp_path: Path) -> InputsFactory:
    """Write a synthetic dataset to disk and wrap it as engine inputs."""

    def make(dataset: SyntheticDataset) -> EngineInputs:
        directory = tmp_path / uuid4().hex
        dataset.write(directory)
        return EngineInputs(
            manifest=dataset.manifest,
            files={
                MATRIX_NAME: directory / MATRIX_NAME,
                METADATA_NAME: directory / METADATA_NAME,
            },
        )

    return make


@pytest.fixture(scope="session")
def small_dataset() -> SyntheticDataset:
    return generate(
        SyntheticConfig(
            dataset_id="small", subjects=40, features=30, informative_features=5,
            log2_fold_change=1.5,
        )
    )  # fmt: skip


def as_uploads(dataset: SyntheticDataset) -> dict[str, BytesIO]:
    return {
        MATRIX_NAME: BytesIO(dataset.counts.to_csv(lineterminator="\n").encode()),
        METADATA_NAME: BytesIO(dataset.metadata.to_csv(lineterminator="\n").encode()),
    }
