"""Following a finding from one run into the others, and writing several up as one study."""

import zipfile
from io import BytesIO
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from apps import cli
from nexus.accounts.models import ApiKey
from nexus.accounts.service import create_key, grant_project
from nexus.core.config import Settings
from nexus.core.database import create_session_factory
from nexus.entities.models import RunEntity
from nexus.entities.service import extracted_for, index_everything, index_run
from nexus.experiments.models import AnalysisRun
from nexus.experiments.worker import Worker
from tests.integration.test_notes import Submit, submit, worker

__all__ = ["submit", "worker"]


def test_a_finding_is_followed_from_one_run_to_another(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    """Two runs over the same cohort name the same genes, which is the link worth having."""
    first = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()
    second = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()

    answered = client.get(f"/api/v1/runs/{first['id']}/entities")
    assert answered.status_code == 200, answered.text
    entities = answered.json()["entities"]
    assert entities, "the run found something, so it should have named it"
    assert all(item["kind"] == "gene" for item in entities)
    assert all(item["matched_on"] == "identifier as the dataset carries it" for item in entities)

    elsewhere = [item for item in entities if item["appears_in"]]
    assert elsewhere, "the second run over the same cohort names the same genes"
    where = elsewhere[0]["appears_in"][0]
    assert where["run_id"] == second["id"]
    assert where["run_kind"] == "biomarker_discovery"
    # A run never lists itself as somewhere else the thing appears.
    assert all(place["run_id"] != first["id"] for item in entities for place in item["appears_in"])


def test_a_run_in_a_project_the_key_cannot_reach_is_not_named(
    client: TestClient, submit: Submit, worker: Worker, engine: Engine
) -> None:
    """A link saying "this also appears somewhere you cannot open" tells too much."""
    mine = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()
    client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()

    with create_session_factory(engine)() as session:
        _, token = create_key(session, "tests-narrow", "reader")
        key = session.scalars(select(ApiKey).where(ApiKey.name == "tests-narrow")).one()
        grant_project(session, key, UUID(mine["project_id"]))
        session.commit()

    # The narrow key reaches the project both runs are in, so it sees the link.
    seen = client.get(
        f"/api/v1/runs/{mine['id']}/entities", headers={"Authorization": f"Bearer {token}"}
    )
    assert seen.status_code == 200
    assert any(item["appears_in"] for item in seen.json()["entities"])

    with create_session_factory(engine)() as session:
        _, outsider = create_key(session, "tests-outsider-entities", "reader")
    refused = client.get(
        f"/api/v1/runs/{mine['id']}/entities", headers={"Authorization": f"Bearer {outsider}"}
    )
    assert refused.status_code == 403


def test_runs_that_finished_before_the_index_can_be_indexed_after(
    client: TestClient, submit: Submit, worker: Worker, engine: Engine
) -> None:
    """The index is filled by the worker, so runs older than it need a pass of their own."""
    run = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()

    with create_session_factory(engine)() as session:
        session.execute(delete(RunEntity))
        session.commit()
    assert client.get(f"/api/v1/runs/{run['id']}/entities").json()["entities"] == []

    with create_session_factory(engine)() as session:
        runs, entities = index_everything(session)
    assert runs == 1
    assert entities > 0
    assert client.get(f"/api/v1/runs/{run['id']}/entities").json()["entities"]

    # Indexing twice records each thing once, rather than twice.
    with create_session_factory(engine)() as session:
        index_everything(session)
    found = client.get(f"/api/v1/runs/{run['id']}/entities").json()["entities"]
    assert len({item["entity_id"] for item in found}) == len(found)


def test_several_runs_are_written_up_as_one_study(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    """The study carries each run's own report, what they agreed on, and every limit."""
    first = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()
    second = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()

    written = client.get(
        "/api/v1/reports/study",
        params={"run_id": [first["id"], second["id"]], "title": "Two looks", "archive": "false"},
    )
    assert written.status_code == 200, written.text
    study = written.text

    assert study.startswith("# Two looks")
    assert "## What was run" in study
    assert first["id"] in study
    assert second["id"] in study
    # Each run's own report is inside, pushed down a level so it sits under the study's.
    assert "### " in study
    assert "## Limits" in study
    assert "not clinically validated" in study
    # The two runs are over the same cohort, so they name the same genes.
    assert "## What the runs named in common" in study
    assert "identifiers agree" in study


def test_the_study_archive_carries_the_runs_behind_it(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    run = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()

    packed = client.get(
        "/api/v1/reports/study", params={"run_id": [run["id"]], "pictures": "false"}
    )
    assert packed.status_code == 200, packed.text
    with zipfile.ZipFile(BytesIO(packed.content)) as archive:
        names = archive.namelist()
        assert "study.md" in names
        assert f"runs/{run['id']}/results.json" in names
        assert f"runs/{run['id']}/report.md" in names
        assert "README.md" in names
        # Figures are named for the run they belong to, since two runs draw the same keys.
        assert all(
            name.startswith(f"figures/{run['id']}-")
            for name in names
            if name.startswith("figures/")
        )
    # One run cannot agree with itself, and the study says so rather than leaving it blank.
    with zipfile.ZipFile(BytesIO(packed.content)) as archive:
        study = archive.read("study.md").decode()
    assert "did not corroborate one another" in study


def test_a_study_cannot_be_asked_for_across_projects_a_key_cannot_reach(
    client: TestClient, submit: Submit, worker: Worker, engine: Engine
) -> None:
    run = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()
    with create_session_factory(engine)() as session:
        _, token = create_key(session, "tests-outsider-study", "reader")
    refused = client.get(
        "/api/v1/reports/study",
        params={"run_id": [run["id"]]},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert refused.status_code == 403


def test_the_study_carries_what_people_wrote_about_the_runs(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    """A study is the runs plus the thinking about them, and whose words are whose is clear."""
    run = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()
    written = client.post(
        "/api/v1/notes",
        json={
            "project_id": run["project_id"],
            "run_id": run["id"],
            "body": "The second cohort is the one to believe.",
            "pinned_figure": "volcano",
        },
    )
    assert written.status_code == 201, written.text

    study = client.get(
        "/api/v1/reports/study", params={"run_id": [run["id"]], "archive": "false"}
    ).text
    assert "### Noted by hand, not by the engine" in study
    assert "> The second cohort is the one to believe." in study
    assert "about the volcano figure" in study


def test_the_study_can_be_written_from_the_command_line(
    client: TestClient,
    submit: Submit,
    worker: Worker,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The same document the route writes, without an API key or a running server."""
    first = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()
    second = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    document = tmp_path / "study.md"
    monkeypatch.setattr(
        "sys.argv",
        ["nexus", "study", first["id"], second["id"], str(document), "--title", "From a terminal"],
    )
    cli.main()
    written = document.read_text()
    assert written.startswith("# From a terminal")
    assert first["id"] in written
    assert second["id"] in written

    packed = tmp_path / "study.zip"
    monkeypatch.setattr("sys.argv", ["nexus", "study", first["id"], str(packed), "--no-pictures"])
    cli.main()
    with zipfile.ZipFile(packed) as archive:
        names = archive.namelist()
    assert "study.md" in names
    assert f"runs/{first['id']}/results.json" in names


def test_a_probe_study_and_a_gene_study_meet_through_the_annotation(
    client: TestClient, session: Session, submit: Submit, worker: Worker
) -> None:
    """Without the platform's own annotation these two runs share nothing at all, which is the
    gap decision 202 closes.
    """
    probes = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()
    genes = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()

    first = session.get(AnalysisRun, UUID(probes["id"]))
    second = session.get(AnalysisRun, UUID(genes["id"]))
    assert first is not None
    assert second is not None
    named = [item.entity_id for item in extracted_for(first.kind, first.result or {})]
    assert named, "the run found something to name"
    # The second run is made to speak in gene symbols, as a run with feature_space=gene_symbol
    # would, and the first keeps its probes.
    second.result = {"differential": {"features": [{"feature_id": "CYP1B1", "q_value": 0.001}]}}
    index_run(session, second)
    index_run(session, first, annotation={named[0]: "CYP1B1 /// 1545"})

    entities = client.get(f"/api/v1/runs/{probes['id']}/entities").json()["entities"]
    through = [item for item in entities if item["entity_id"] == "CYP1B1"]
    assert through, "the gene behind the probe should be indexed beside it"
    assert through[0]["matched_on"] == "gene the dataset's own annotation gives for the feature"
    assert through[0]["role"].endswith(f"measured as {named[0]}")
    where = through[0]["appears_in"]
    assert [place["run_id"] for place in where] == [genes["id"]]
    # The other end rested on its own identifier, and the reader is told so.
    assert where[0]["matched_on"] == "identifier as the dataset carries it"
    # The probe itself is still indexed as a probe, and still matches only a probe.
    probe_row = next(item for item in entities if item["entity_id"] == named[0])
    assert probe_row["matched_on"] == "identifier as the dataset carries it"
    assert probe_row["appears_in"] == []
