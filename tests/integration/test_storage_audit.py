"""What the database says is stored, checked against the store."""

import argparse
from types import SimpleNamespace

import pytest
from pydantic import BaseModel
from sqlalchemy.orm import Session

from apps import cli
from nexus.core.config import Settings
from nexus.core.errors import NexusError
from nexus.core.integrity import audit_results, audit_storage
from nexus.core.storage import LocalObjectStore
from nexus.datasets.service import register_dataset
from nexus.datasets.synthetic import SyntheticDataset
from nexus.engines.registry import ENGINES
from nexus.experiments.models import AnalysisRun, ModelRecord
from nexus.projects.service import create_project
from tests.conftest import as_uploads


def stocked(session: Session, store: LocalObjectStore, dataset: SyntheticDataset) -> AnalysisRun:
    """A dataset, a run with a report and a table, and a stored model."""
    project = create_project(session, "storage audit")
    job = register_dataset(session, store, dataset.manifest, as_uploads(dataset), 10**6)
    assert job.dataset_version_id is not None
    report = store.put_bytes(b"# A report\n")
    table = store.put_bytes(b"feature,value\nGENE1,1\n")
    model = store.put_bytes(b"not really a model")
    run = AnalysisRun(
        project_id=project.id,
        dataset_version_id=job.dataset_version_id,
        kind="biomarker_discovery",
        status="succeeded",
        config={},
        report_key=report.key,
        table_keys={"features": table.key},
    )
    session.add(run)
    session.flush()
    session.add(
        ModelRecord(
            run_id=run.id,
            name="random_forest",
            is_primary=True,
            context={},
            metrics={},
            storage_key=model.key,
            sha256=model.sha256,
            size_bytes=model.size_bytes,
        )
    )
    session.commit()
    return run


def test_a_sound_store_is_reported_as_sound(
    session: Session, store: LocalObjectStore, small_dataset: SyntheticDataset
) -> None:
    stocked(session, store, small_dataset)
    audit = audit_storage(session, store)
    assert audit.sound
    assert audit.broken == []
    assert audit.objects == 5
    assert audit.records == 5
    assert audit.checksums_read


def test_each_kind_of_missing_object_is_named_with_what_holds_it(
    session: Session,
    store: LocalObjectStore,
    small_dataset: SyntheticDataset,
) -> None:
    """A run keeps its result and its figures when its report is gone, so nothing else notices."""
    run = stocked(session, store, small_dataset)
    for key in [run.report_key, *run.table_keys.values()]:
        assert key is not None
        store.verified_path(key).unlink()
    audit = audit_storage(session, store, read_checksums=False)
    assert not audit.sound
    assert audit.missing == 2
    assert audit.corrupt == 0
    assert {item.kind for item in audit.broken} == {"report", "table"}
    assert {item.name for item in audit.broken} == {"report.md", "features.csv"}
    assert all(f"run {run.id}" in item.owner for item in audit.broken)
    assert all(item.named_by == 1 for item in audit.broken)
    assert all(item.problem == "missing" for item in audit.broken)


def test_content_that_no_longer_matches_its_digest_is_only_found_by_reading_it(
    session: Session, store: LocalObjectStore, small_dataset: SyntheticDataset
) -> None:
    run = stocked(session, store, small_dataset)
    assert run.report_key is not None
    path = store.verified_path(run.report_key)
    path.chmod(0o600)
    path.write_bytes(b"# Another report entirely\n")
    assert audit_storage(session, store, read_checksums=False).sound
    audit = audit_storage(session, store)
    assert audit.corrupt == 1
    assert audit.missing == 0
    assert audit.broken[0].problem == "wrong content"
    assert audit.broken[0].kind == "report"


def test_an_object_several_records_share_is_checked_once_and_says_how_many_name_it(
    session: Session, store: LocalObjectStore, small_dataset: SyntheticDataset
) -> None:
    """De-duplication means one missing object can break several runs at once."""
    first = stocked(session, store, small_dataset)
    second = AnalysisRun(
        project_id=first.project_id,
        dataset_version_id=first.dataset_version_id,
        kind="biomarker_external_validation",
        status="succeeded",
        config={},
        report_key=first.report_key,
        table_keys=dict(first.table_keys),
    )
    session.add(second)
    session.commit()
    audit = audit_storage(session, store)
    assert audit.objects == 5
    assert audit.records == 7
    store.verified_path(first.report_key or "").unlink()
    broken = audit_storage(session, store).broken
    assert len(broken) == 1
    assert broken[0].named_by == 2


def test_a_run_with_no_report_is_simply_not_counted(
    session: Session, store: LocalObjectStore, small_dataset: SyntheticDataset
) -> None:
    run = stocked(session, store, small_dataset)
    run.report_key = None
    session.commit()
    audit = audit_storage(session, store)
    assert audit.sound
    assert audit.objects == 4


def test_the_command_says_what_it_checked(
    session: Session,
    store: LocalObjectStore,
    small_dataset: SyntheticDataset,
    settings: Settings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stocked(session, store, small_dataset)
    cli._check_storage(settings, argparse.Namespace(quick=False))
    printed = capsys.readouterr().out
    assert "5 stored objects named by 5 records, checked present and intact" in printed
    assert "Nothing is missing." in printed


def test_the_command_fails_and_names_what_is_gone(
    session: Session,
    store: LocalObjectStore,
    small_dataset: SyntheticDataset,
    settings: Settings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = stocked(session, store, small_dataset)
    assert run.report_key is not None
    store.verified_path(run.report_key).unlink()
    with pytest.raises(NexusError) as raised:
        cli._check_storage(settings, argparse.Namespace(quick=True))
    assert "1 missing and 0 with the wrong content" in raised.value.message
    printed = capsys.readouterr().out
    assert "checked present\n" in printed
    assert "missing: report report.md of biomarker_discovery run" in printed


def test_a_stored_result_that_still_fits_its_schema_is_not_reported(
    session: Session,
    store: LocalObjectStore,
    small_dataset: SyntheticDataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through a stand-in engine, so the check itself is tested rather than one schema's fields."""

    class Tiny(BaseModel):
        sample_count: int

    stand_in = SimpleNamespace(kind="tiny", result_type=Tiny)
    monkeypatch.setitem(ENGINES, "tiny", stand_in)
    run = stocked(session, store, small_dataset)
    run.kind = "tiny"
    run.result = {"sample_count": 4}
    session.commit()
    audit = audit_results(session)
    assert audit.results == 1
    assert audit.unreadable == []
    assert audit.unknown_kinds == []


def test_a_result_written_before_a_field_existed_is_named_not_hidden(
    session: Session, store: LocalObjectStore, small_dataset: SyntheticDataset
) -> None:
    run = stocked(session, store, small_dataset)
    run.result = {"sample_count": 4}
    session.commit()
    audit = audit_results(session)
    assert audit.results == 1
    assert len(audit.unreadable) == 1
    assert audit.unreadable[0].run == str(run.id)
    assert audit.unreadable[0].kind == "biomarker_discovery"
    assert ":" in audit.unreadable[0].problem


def test_a_kind_no_engine_answers_for_is_reported_rather_than_skipped(
    session: Session, store: LocalObjectStore, small_dataset: SyntheticDataset
) -> None:
    run = stocked(session, store, small_dataset)
    run.kind = "retired_engine"
    run.result = {"anything": 1}
    session.commit()
    audit = audit_results(session)
    assert audit.results == 0
    assert audit.unknown_kinds == ["retired_engine"]
