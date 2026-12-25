"""Settings from the environment and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError

_DEVELOPMENT_PASSWORD = "nexus_dev_password"  # noqa: S105  # nosec B105 - refused in production


class Settings(BaseSettings):
    """Unknown keys in .env are ignored."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
        # Validation errors would otherwise print the rejected value, such as a password.
        hide_input_in_errors=True,
    )

    app_env: Literal["development", "test", "production"] = Field(
        default="development",
        description=(
            "Which installation this is. 'production' refuses the development database password "
            "and is the only one meant to hold anybody else's data."
        ),
    )
    app_name: str = Field(
        default="NEXUS BioAI", min_length=1, description="Name the API reports about itself"
    )
    api_v1_prefix: str = Field(
        default="/api/v1",
        pattern=r"^(/[A-Za-z0-9_-]+)+$",
        description="Path every version 1 route hangs under",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Lowest level written to the log"
    )

    database_url: SecretStr = Field(
        default=SecretStr(
            f"postgresql+psycopg://nexus:{_DEVELOPMENT_PASSWORD}@localhost:5432/nexus"
        ),
        description=(
            "PostgreSQL connection URL, which must start postgresql+psycopg:// and name a "
            "database. It holds a password, so it is never printed back"
        ),
    )
    database_pool_size: int = Field(
        default=5, ge=1, le=100, description="Connections held open to the database"
    )
    database_connect_timeout_seconds: int = Field(
        default=5, ge=1, le=60, description="How long a new connection may take before it fails"
    )

    object_storage_backend: Literal["local"] = Field(
        default="local",
        description="Where results, reports and figures are kept. Only the local "
        "directory is implemented",
    )
    object_storage_path: Path = Field(
        default=Path("var/objects"),
        description="Directory the local object store writes under, read against its own root",
    )
    max_upload_bytes: int = Field(
        default=200 * 1024 * 1024,
        ge=1024,
        description="Largest dataset file the API accepts in one upload",
    )

    # 0 turns the limit off, for a single-user machine or a proxy that limits instead.
    rate_limit_per_minute: int = Field(
        default=240,
        ge=0,
        le=100_000,
        description="Requests an API key may make in a minute. 0 turns the limit off",
    )
    rate_limit_burst: int = Field(
        default=60,
        ge=1,
        le=100_000,
        description="Requests a key may make at once before the per-minute rate holds it back",
    )
    # The ceiling on stored dataset bytes, counted after de-duplication. 0 turns the check off.
    storage_quota_bytes: int = Field(
        default=20 * 1024**3,
        ge=0,
        description=(
            "Ceiling on stored dataset bytes, counted after de-duplication. 0 turns the check off"
        ),
    )
    # Record every read of research data, not only changes. One row per read.
    audit_reads: bool = Field(
        default=False, description="Write an audit note for reads as well as writes"
    )
    # Serve the read-only browser dashboard at /dashboard. It uses the same API keys and roles.
    dashboard_enabled: bool = Field(
        default=True, description="Serve the browser workstation beside the API"
    )

    allowed_hosts: list[str] = Field(
        default=["localhost", "127.0.0.1"],
        description=(
            "Host names the API answers to. The wildcard is refused, so a new deployment names "
            "its own host"
        ),
    )
    cors_origins: list[str] = Field(
        default=[],
        description=(
            "Origins a browser may call the API from. Empty means none, and the wildcard is refused"
        ),
    )

    enable_gpu: Literal["auto", "on", "off"] = Field(
        default="auto",
        description=(
            "'auto' uses a GPU where torch finds one, 'on' requires one and fails without it, "
            "'off' never uses one"
        ),
    )
    ml_n_jobs: int = Field(
        default=-1,
        ge=-1,
        description="Processes scikit-learn may use. -1 is every core; 0 is refused",
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_case_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @field_validator("ml_n_jobs")
    @classmethod
    def _non_zero_jobs(cls, value: int) -> int:
        if value == 0:
            raise ValueError("ML_N_JOBS must be -1 or a positive number")
        return value

    @field_validator("database_url")
    @classmethod
    def _postgres_url(cls, value: SecretStr) -> SecretStr:
        # Error messages deliberately omit the URL, which contains a password.
        try:
            url = make_url(value.get_secret_value())
        except ArgumentError:
            raise ValueError("DATABASE_URL is not a valid database URL") from None
        if url.drivername != "postgresql+psycopg":
            raise ValueError("DATABASE_URL must start with postgresql+psycopg://")
        if not url.database:
            raise ValueError("DATABASE_URL must name a database")
        return value

    @field_validator("cors_origins", "allowed_hosts")
    @classmethod
    def _no_wildcard(cls, value: list[str]) -> list[str]:
        if "*" in value:
            raise ValueError("list explicit values; the wildcard '*' is not accepted")
        return value

    @model_validator(mode="after")
    def _refuse_development_password_in_production(self) -> Self:
        if self.app_env == "production" and self.sqlalchemy_url.password == _DEVELOPMENT_PASSWORD:
            raise ValueError("the development database password cannot be used in production")
        return self

    @property
    def sqlalchemy_url(self) -> URL:
        """str() masks the password."""
        return make_url(self.database_url.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    return Settings()
