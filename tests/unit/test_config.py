import os
from typing import Any

import pytest
from pydantic import ValidationError

from nexus.core.config import Settings


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        for variant in (name, name.upper()):
            if variant in os.environ:
                monkeypatch.delenv(variant)


def load(**values: Any) -> Settings:
    return Settings(_env_file=None, **values)


def test_defaults_are_usable() -> None:
    settings = load()
    assert settings.sqlalchemy_url.host == "localhost"
    assert settings.cors_origins == []


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("CORS_ORIGINS", '["http://localhost:5173"]')
    settings = load()
    assert settings.log_level == "DEBUG"
    assert settings.cors_origins == ["http://localhost:5173"]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("app_env", "staging"),
        ("api_v1_prefix", "api/v1"),
        ("api_v1_prefix", "/api/v1/"),
        ("log_level", "LOUD"),
        ("database_pool_size", 0),
        ("database_url", "sqlite:///x.db"),
        ("database_url", "postgresql+psycopg://user:hunter2@host"),
        ("database_url", "nonsense hunter2"),
        ("cors_origins", ["*"]),
        ("allowed_hosts", ["*"]),
        ("ml_n_jobs", 0),
    ],
)
def test_invalid_values_are_rejected(name: str, value: object) -> None:
    with pytest.raises(ValidationError) as caught:
        load(**{name: value})
    assert "hunter2" not in str(caught.value)


def test_production_refuses_the_development_password() -> None:
    with pytest.raises(ValidationError, match="development database password"):
        load(app_env="production")
    url = "postgresql+psycopg://nexus:a-real-secret@db/nexus"
    assert load(app_env="production", database_url=url).app_env == "production"


def test_password_is_masked_when_settings_are_printed() -> None:
    settings = load(database_url="postgresql+psycopg://nexus:hunter2@db/nexus")
    assert "hunter2" not in repr(settings)
    assert "hunter2" not in str(settings.sqlalchemy_url)
