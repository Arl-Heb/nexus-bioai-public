"""Runs queued jobs, with PostgreSQL as the queue.

The worker holds an advisory lock while it works. If it dies Postgres lets go, so running but
unlocked means abandoned.
"""

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psutil
from pydantic import BaseModel, ValidationError
from sqlalchemy import Engine, func, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from nexus.core.audit import record_event
from nexus.core.database import SessionFactory, create_session_factory
from nexus.core.errors import NexusError
from nexus.core.logging import log_context
from nexus.core.storage import LocalObjectStore
from nexus.datasets.features import ENTREZ_COLUMN, GENE_COLUMN, MULTIPLE, read_annotation
from nexus.datasets.manifest import DatasetManifest, FileRole
from nexus.datasets.service import get_version, verified_files
from nexus.engines.base import EngineInputs, ReferenceDataset, TrainedModel
from nexus.engines.registry import ENGINES, get_engine
from nexus.entities.service import index_run
from nexus.experiments.model_store import load_model, save_estimator
from nexus.experiments.models import AnalysisRun, ModelRecord
from nexus.experiments.provenance import collect_provenance
from nexus.experiments.service import get_model, get_run
from nexus.figures import figures_section

logger = logging.getLogger(__name__)


def _lock_key(run_id: UUID) -> int:
    """Postgres wants a signed 64-bit number."""
    return int.from_bytes(run_id.bytes[:8], signed=True)


def stored_form(result: BaseModel, kind: str) -> dict[str, Any]:
    """The result as it will be stored, checked against the schema that has to read it back.

    Serialising through JSON turns NaN, which PostgreSQL rejects, into null. A null where the
    schema wants a number cannot be read back, and a run nobody can read is a run lost, so this
    fails here, where the reason is still in front of us, rather than at whoever opens the run.
    """
    # A kind with no engine is only reachable from a test or a retired engine's old run; there is
    # nothing to compare the result against then, and the round trip below is still worth doing.
    known = ENGINES.get(kind)
    declared = known.result_type if known else type(result)
    if not isinstance(result, declared):
        raise NexusError(
            f"The {kind} engine returned a {type(result).__name__} where it declares "
            f"{declared.__name__}, so a reader loading this run would use the wrong schema."
        )
    stored: dict[str, Any] = json.loads(result.model_dump_json())
    try:
        type(result).model_validate(stored)
    except ValidationError as error:
        raise NexusError(
            f"The {kind} result does not survive being stored and read back: "
            f"{error.error_count()} of its fields came back as null against a type that does not "
            f"allow it, usually a nan. {error}"
        ) from error
    return stored


class Worker:
    def __init__(self, engine: Engine, store: LocalObjectStore, n_jobs: int) -> None:
        self._engine = engine
        self._sessions: SessionFactory = create_session_factory(engine)
        self._store = store
        self._n_jobs = n_jobs

    def run_next(self) -> UUID | None:
        """Returns the run's id, or None if the queue is empty."""
        with self._claim() as run_id:
            if run_id is not None:
                with log_context(run_id=str(run_id)):
                    self._execute(run_id)
            return run_id

    def fail_abandoned(self) -> list[UUID]:
        """Otherwise they'd look like they're running forever."""
        abandoned = []
        with self._sessions() as session:
            query = (
                select(AnalysisRun)
                .where(AnalysisRun.status == "running")
                .with_for_update(skip_locked=True)
            )
            for run in session.scalars(query):
                # The transaction-level variant is released by the commit below.
                if session.scalar(select(func.pg_try_advisory_xact_lock(_lock_key(run.id)))):
                    _fail(session, run, "worker_lost", "The worker stopped before the run finished")
                    abandoned.append(run.id)
            session.commit()
        return abandoned

    @contextmanager
    def _claim(self) -> Iterator[UUID | None]:
        with self._engine.connect() as connection:
            run_id = connection.scalar(
                select(AnalysisRun.id)
                .where(AnalysisRun.status == "queued")
                .order_by(AnalysisRun.created_at)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if run_id is None:
                yield None
                return
            # Lock before the status becomes visible, so that the run never looks abandoned.
            connection.execute(select(func.pg_advisory_lock(_lock_key(run_id))))
            try:
                connection.execute(
                    update(AnalysisRun)
                    .where(AnalysisRun.id == run_id)
                    .values(status="running", started_at=datetime.now(UTC))
                )
                connection.commit()
                yield run_id
            finally:
                # Closing the connection, rather than returning it to the pool, frees the lock.
                connection.invalidate()

    def _execute(self, run_id: UUID) -> None:
        started = time.monotonic()
        logger.info("run started")
        try:
            self._compute(run_id)
        except NexusError as error:
            logger.warning("run rejected", extra={"code": error.code})
            self._record_failure(run_id, error.code, error.message)
        except Exception:
            # The worker must outlive any single run.
            logger.exception("run failed")
            self._record_failure(run_id, "internal_error", "Internal error; see the worker log")
        else:
            logger.info(
                "run succeeded",
                extra={
                    "duration_seconds": round(time.monotonic() - started, 3),
                    "worker_memory_bytes": psutil.Process().memory_info().rss,
                },
            )

    def _compute(self, run_id: UUID) -> None:
        with self._sessions() as session:
            run = get_run(session, run_id)
            engine = get_engine(run.kind)
            config = engine.config_type.model_validate(run.config)
            manifest = run.dataset_version.parsed_manifest
            provenance = collect_provenance(run)
            inputs = EngineInputs(
                manifest=manifest,
                files=verified_files(self._store, run.dataset_version),
                n_jobs=self._n_jobs,
                model=self._load_model(session, run),
                reference=self._load_reference(session, run),
                report_stage=lambda stage: self._set_stage(run_id, stage),
            )
            # Do not hold a transaction open while computing.
            session.commit()

            output = engine.run(config, inputs)

            result = stored_form(output.result, run.kind)
            report = engine.render_report(result, manifest, provenance)
            # The figures are built from the stored result, so the section is the same whoever
            # asks for it, and the report says which figures belong to it.
            section = figures_section(run.kind, result, run.id)
            if section:
                report = report.rstrip("\n") + "\n\n" + "\n".join(section)
            run.provenance = provenance
            run.result = result
            run.report_key = self._store.put_bytes(report.encode()).key
            run.table_keys = {
                name: self._store.put_bytes(content).key for name, content in output.tables.items()
            }
            for model in output.models:
                session.add(self._registered(run, model))
            run.status = "succeeded"
            run.stage = None
            run.finished_at = datetime.now(UTC)
            record_event(session, "run.succeeded", run)
            session.commit()
            # Indexed after the run is safely stored, and separately: a result that cannot be
            # indexed is still a result, so a fault here must not lose the run.
            try:
                index_run(session, run, annotation=self._gene_annotation(run, manifest, inputs))
            except SQLAlchemyError:
                logger.exception(
                    "the run's entities could not be indexed", extra={"run": str(run.id)}
                )
                session.rollback()

    def _gene_annotation(
        self, run: AnalysisRun, manifest: DatasetManifest, inputs: EngineInputs
    ) -> dict[str, str] | None:
        """The probe-to-gene mapping this dataset carries, so a run that worked in probes can
        be found by a run that worked in genes.

        None where the run already worked in genes, or the dataset has no annotation.
        """
        if run.config.get("feature_space", "feature") != "feature":
            return None
        file = manifest.optional_file(FileRole.FEATURE_ANNOTATION)
        if file is None:
            return None
        try:
            path = inputs.files[file.name]
            symbols = read_annotation(path, GENE_COLUMN)
            try:
                identifiers = read_annotation(path, ENTREZ_COLUMN)
            except NexusError:
                # An annotation fetched before the gene id column existed carries symbols only.
                identifiers = {}
        except (NexusError, KeyError, OSError):
            logger.warning("the feature annotation could not be read", extra={"run": str(run.id)})
            return None
        # One entry per name the annotation gives, symbol or stable id, because a gene-level run
        # may have worked in either.
        return {
            probe: MULTIPLE.join(
                part for part in (symbols.get(probe, ""), identifiers.get(probe, "")) if part
            )
            for probe in set(symbols) | set(identifiers)
        }

    def _load_model(self, session: Session, run: AnalysisRun) -> TrainedModel | None:
        if "model_id" not in run.config:
            return None
        return load_model(self._store, get_model(session, UUID(run.config["model_id"])))

    def _load_reference(self, session: Session, run: AnalysisRun) -> ReferenceDataset | None:
        key = run.config.get("reference_dataset_version_id")
        if key is None:
            return None
        version = get_version(session, UUID(key))
        return ReferenceDataset(
            dataset_id=version.dataset.slug,
            version=version.version,
            content_sha256=version.content_sha256,
            manifest=version.parsed_manifest,
            files=verified_files(self._store, version),
        )

    def _registered(self, run: AnalysisRun, model: TrainedModel) -> ModelRecord:
        stored = save_estimator(self._store, model.estimator)
        return ModelRecord(
            run_id=run.id,
            name=model.name,
            is_primary=model.is_primary,
            context=model.context,
            metrics=model.metrics,
            storage_key=stored.key,
            sha256=stored.sha256,
            size_bytes=stored.size_bytes,
        )

    def _set_stage(self, run_id: UUID, stage: str) -> None:
        logger.info("run stage", extra={"stage": stage})
        with self._sessions() as session:
            session.execute(update(AnalysisRun).where(AnalysisRun.id == run_id).values(stage=stage))
            session.commit()

    def _record_failure(self, run_id: UUID, code: str, message: str) -> None:
        with self._sessions() as session:
            _fail(session, get_run(session, run_id), code, message)
            session.commit()


def _fail(session: Session, run: AnalysisRun, code: str, message: str) -> None:
    run.status = "failed"
    run.error = {"code": code, "message": message, "stage": run.stage}
    run.finished_at = datetime.now(UTC)
    record_event(session, "run.failed", run, code=code)
