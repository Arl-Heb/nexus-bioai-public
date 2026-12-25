"""What an engine has to provide.

Engines only compute. The platform handles the database, storage and job state.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from nexus.datasets.manifest import DatasetManifest, Modality


class EngineConfig(BaseModel):
    """Strict and immutable. Stored with every run."""

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True)
class TrainedModel:
    """A fitted estimator plus what's needed to use it on other data."""

    name: str
    estimator: Any
    context: dict[str, Any]
    metrics: dict[str, Any]
    is_primary: bool


@dataclass(frozen=True)
class ReferenceDataset:
    dataset_id: str
    version: int
    content_sha256: str
    manifest: DatasetManifest
    files: Mapping[str, Path]


@dataclass(frozen=True)
class EngineInputs:
    manifest: DatasetManifest
    files: Mapping[str, Path]
    n_jobs: int = 1
    # Set only for engines whose configuration has a ``model_id``.
    model: TrainedModel | None = None
    # Set only for engines whose configuration has a ``reference_dataset_version_id``.
    reference: ReferenceDataset | None = None
    # Called with a short label as the work moves through its stages.
    report_stage: Callable[[str], None] = field(default=lambda stage: None)


@dataclass(frozen=True)
class EngineOutput:
    result: BaseModel
    models: list[TrainedModel] = field(default_factory=list)
    # Full tables to store beside the result, as CSV bytes keyed by name. A result is one JSON
    # document that a reader loads to see a summary; a genome-wide table is not that.
    tables: dict[str, bytes] = field(default_factory=dict)


class Engine(Protocol):
    kind: ClassVar[str]
    modality: ClassVar[Modality]
    config_type: ClassVar[type[EngineConfig]]
    # The schema `run` fills in. Declared so a stored result can be read back without running the
    # engine again, which is how an old run is checked against today's code.
    result_type: ClassVar[type[BaseModel]]

    def run(self, config: Any, inputs: EngineInputs) -> EngineOutput:  # noqa: ANN401
        ...

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str: ...


@runtime_checkable
class ModelEngine(Protocol):
    def render_model_card(
        self,
        name: str,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
        validations: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    ) -> str:
        """`validations` holds the result and provenance of each run that evaluated the model."""
        ...
