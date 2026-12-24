"""Request and response bodies. Never put storage keys in here."""

from datetime import datetime
from typing import Annotated, Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from nexus.accounts.models import Role
from nexus.experiments.models import RunStatus
from nexus.notebook.models import BODY_LIMIT


class _FromOrm(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page[Item](BaseModel):
    items: list[Item]
    total: int


class ProjectCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    description: str = Field(default="", max_length=5000)


class ProjectRead(_FromOrm):
    id: UUID
    name: str
    description: str
    created_at: datetime


class DatasetFileRead(_FromOrm):
    name: str
    role: str
    sha256: str
    size_bytes: int


class DatasetVersionSummary(_FromOrm):
    id: UUID
    version: int
    content_sha256: str
    summary: dict[str, Any]
    issues: list[dict[str, Any]]
    created_at: datetime


class DatasetVersionDetail(DatasetVersionSummary):
    manifest: dict[str, Any]
    pipeline_version: str
    files: list[DatasetFileRead]


class DatasetSummary(_FromOrm):
    slug: str
    name: str
    modality: str
    organism: str
    source_repository: str
    created_at: datetime
    versions: list[DatasetVersionSummary]


class DatasetDetail(DatasetSummary):
    description: str
    versions: list[DatasetVersionDetail]  # type: ignore[assignment]


class IngestionJobRead(_FromOrm):
    id: UUID
    dataset_slug: str
    status: str
    issues: list[dict[str, Any]]
    error: str | None
    dataset_version_id: UUID | None
    created_at: datetime
    finished_at: datetime | None


class RunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: UUID
    dataset_version_id: UUID
    kind: str = Field(max_length=100, examples=["biomarker_discovery"])
    config: dict[str, Any] = Field(
        examples=[
            {"label_column": "condition", "positive_class": "case", "negative_class": "control"}
        ]
    )


class RunRead(_FromOrm):
    id: UUID
    project_id: UUID
    dataset_version_id: UUID
    rerun_of_id: UUID | None
    kind: str
    status: RunStatus
    stage: str | None
    config: dict[str, Any]
    error: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    # Names of the full tables the run wrote, each downloadable as CSV.
    tables: list[str] = []


class RunActivity(BaseModel):
    """What has moved since a reader last looked, and the moment to ask from next."""

    runs: list[RunRead]
    watermark: datetime
    """Pass this back as ``since`` next time. It is held a little behind the clock, so a run
    may appear twice; match on the run's identifier rather than counting."""
    more: bool
    """True when the page filled up and the watermark stopped where it stopped: ask again at
    once rather than waiting, because there is more to catch up on."""


class EntityAppearance(BaseModel):
    """One other run that named the same thing, and how it named it."""

    run_id: UUID
    run_kind: str
    role: str
    label: str
    matched_on: str
    """What that end rests on, which need not be what this end rests on: a probe-level run
    meets a gene-level one through the platform's annotation."""


class EntityLinkRead(BaseModel):
    """One thing a run named, and everywhere else it turns up."""

    entity_id: str
    kind: str
    label: str
    role: str
    matched_on: str
    """What this entry rests on. Identifiers are matched as the data carries them; a probe and
    a gene symbol meet only where the dataset carried its platform's annotation, and such an
    entry says so."""
    appears_in: list[EntityAppearance]


class RunEntities(BaseModel):
    run_id: UUID
    entities: list[EntityLinkRead]


class NoteCreate(BaseModel):
    """A note to write. It belongs to a project, and to one run inside it where there is one."""

    project_id: UUID
    run_id: UUID | None = None
    body: Annotated[str, StringConstraints(min_length=1, max_length=BODY_LIMIT)]
    pinned_figure: Annotated[str | None, StringConstraints(max_length=100)] = None


class NoteUpdate(BaseModel):
    """What to change about a note. Anything left out is left alone."""

    body: Annotated[str | None, StringConstraints(min_length=1, max_length=BODY_LIMIT)] = None
    pinned_figure: Annotated[str | None, StringConstraints(max_length=100)] = None
    unpin: bool = False

    @model_validator(mode="after")
    def _check_pin(self) -> Self:
        if self.unpin and self.pinned_figure:
            raise ValueError("either pin the note to a figure or unpin it, not both")
        if self.body is None and self.pinned_figure is None and not self.unpin:
            raise ValueError("an edit that changes nothing is not an edit")
        return self


class NoteRead(_FromOrm):
    id: UUID
    project_id: UUID
    run_id: UUID | None
    body: str
    pinned_figure: str | None
    created_at: datetime
    updated_at: datetime


class NoteRevisionRead(_FromOrm):
    """What a note said before an edit replaced those words."""

    id: UUID
    note_id: UUID
    body: str
    pinned_figure: str | None
    replaced_at: datetime


class ModelRead(_FromOrm):
    id: UUID
    run_id: UUID
    name: str
    is_primary: bool
    metrics: dict[str, Any]
    sha256: str
    size_bytes: int
    created_at: datetime


class RunResults(BaseModel):
    run_id: UUID
    kind: str
    provenance: dict[str, Any]
    models: list[ModelRead]
    result: dict[str, Any]


class FigureRead(BaseModel):
    """One figure of a run: a Vega-Lite specification with its data inside it."""

    key: str
    title: str
    note: str
    # What the figure shows, in words, for a reader who is not looking at it.
    description: str
    spec: dict[str, Any]


class RunFigures(BaseModel):
    run_id: UUID
    kind: str
    figures: list[FigureRead]


class RunComparison(BaseModel):
    runs: list[dict[str, Any]]
    config_differences: dict[str, dict[str, Any]]
    same_dataset_version: bool
    # One figure of the runs side by side, when they report a metric in common.
    figures: list[FigureRead] = []


class Health(BaseModel):
    status: str
    version: str


class Readiness(BaseModel):
    status: str
    schema_revision: str


class EngineRead(BaseModel):
    kind: str
    modality: str
    config_schema: dict[str, Any]


class ApiKeyCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    role: Role = "reader"
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)
    project_ids: list[UUID] = Field(default_factory=list, max_length=100)


class ApiKeyRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    role: Role
    created_at: datetime
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None


class ApiKeyCreated(ApiKeyRead):
    """The only response that carries a token. It is not stored and cannot be fetched again."""

    token: str
    projects: list[UUID]


class StorageUsage(BaseModel):
    """Stored dataset bytes, counting content shared between versions once."""

    used_bytes: int
    quota_bytes: int | None
    remaining_bytes: int | None
