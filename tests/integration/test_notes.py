"""Notes kept beside a project and its runs."""

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from nexus.accounts.models import ApiKey
from nexus.accounts.service import create_key, grant_project
from nexus.core.database import create_session_factory
from nexus.core.storage import LocalObjectStore
from nexus.datasets.service import register_dataset
from nexus.datasets.synthetic import SyntheticDataset
from nexus.experiments.worker import Worker
from tests.conftest import as_uploads

Submit = Callable[..., Any]


def _moment(stamped: str) -> datetime:
    """Compare as times. As text, ".9" sorts after ".85", which made this flaky."""
    return datetime.fromisoformat(stamped)


def test_a_note_is_written_read_edited_and_removed(client: TestClient) -> None:
    project = client.post("/api/v1/projects", json={"name": "stomach study"}).json()["id"]

    written = client.post(
        "/api/v1/notes",
        json={"project_id": project, "body": "Second study does not replicate the first."},
    )
    assert written.status_code == 201, written.text
    note = written.json()
    assert note["run_id"] is None
    assert note["pinned_figure"] is None
    # Both default to clock_timestamp(), which is read again for each column, so a fresh note
    # can carry two stamps a few microseconds apart. What matters is that it has not been
    # edited, not that one INSERT took no time at all.
    assert _moment(note["updated_at"]) - _moment(note["created_at"]) < timedelta(seconds=1)
    assert _moment(note["updated_at"]) >= _moment(note["created_at"])

    listed = client.get("/api/v1/notes", params={"project_id": project}).json()
    assert [item["id"] for item in listed["items"]] == [note["id"]]
    assert listed["total"] == 1

    edited = client.patch(
        f"/api/v1/notes/{note['id']}", json={"body": "Lactobacillus is the only lead."}
    )
    assert edited.status_code == 200, edited.text
    assert edited.json()["body"] == "Lactobacillus is the only lead."
    # The same note, not a new one, and it says when it was last touched.
    assert edited.json()["id"] == note["id"]
    assert _moment(edited.json()["updated_at"]) > _moment(note["updated_at"])

    assert client.delete(f"/api/v1/notes/{note['id']}").status_code == 204
    assert client.get(f"/api/v1/notes/{note['id']}").status_code == 404
    assert client.get("/api/v1/notes", params={"project_id": project}).json()["total"] == 0


def test_a_note_about_a_run_can_pin_one_of_its_figures(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    submitted = submit()
    assert submitted.status_code == 202, submitted.text
    run = client.get(f"/api/v1/runs/{submitted.json()['id']}").json()
    worker.run_next()
    note = client.post(
        "/api/v1/notes",
        json={
            "project_id": run["project_id"],
            "run_id": run["id"],
            "body": "The near-perfect scores are the contrast, not the model.",
            "pinned_figure": "roc_curve",
        },
    )
    assert note.status_code == 201, note.text
    assert note.json()["pinned_figure"] == "roc_curve"

    # A project's notes include its runs' notes, because the notebook is the project's.
    everything = client.get("/api/v1/notes", params={"project_id": run["project_id"]}).json()
    assert everything["total"] == 1
    loose = client.get(
        "/api/v1/notes", params={"project_id": run["project_id"], "project_notes_only": True}
    ).json()
    assert loose["total"] == 0
    about_the_run = client.get("/api/v1/notes", params={"run_id": run["id"]}).json()
    assert about_the_run["total"] == 1

    unpinned = client.patch(f"/api/v1/notes/{note.json()['id']}", json={"unpin": True})
    assert unpinned.json()["pinned_figure"] is None


def test_a_figure_cannot_be_pinned_to_a_note_about_no_run(client: TestClient) -> None:
    """A figure belongs to a run, so pinning one to a project note points at nothing."""
    project = client.post("/api/v1/projects", json={"name": "p"}).json()["id"]
    refused = client.post(
        "/api/v1/notes",
        json={"project_id": project, "body": "a thought", "pinned_figure": "roc_curve"},
    )
    assert refused.status_code == 422
    assert refused.json()["error"]["details"][0]["code"] == "figure_without_run"


def test_a_note_cannot_reach_across_projects(client: TestClient, submit: Submit) -> None:
    """A note in one project about another project's run would link what access separates."""
    submitted = submit()
    run = client.get(f"/api/v1/runs/{submitted.json()['id']}").json()
    other = client.post("/api/v1/projects", json={"name": "elsewhere"}).json()["id"]
    refused = client.post(
        "/api/v1/notes",
        json={"project_id": other, "run_id": run["id"], "body": "about your run"},
    )
    assert refused.status_code == 422
    assert refused.json()["error"]["details"][0]["code"] == "run_in_another_project"


def test_a_note_needs_a_project_that_exists(client: TestClient) -> None:
    missing = client.post(
        "/api/v1/notes", json={"project_id": str(uuid4()), "body": "into the void"}
    )
    assert missing.status_code == 404


def test_an_empty_note_and_an_empty_edit_are_both_refused(client: TestClient) -> None:
    project = client.post("/api/v1/projects", json={"name": "p"}).json()["id"]
    assert client.post("/api/v1/notes", json={"project_id": project, "body": ""}).status_code == 422
    note = client.post("/api/v1/notes", json={"project_id": project, "body": "x"}).json()
    assert client.patch(f"/api/v1/notes/{note['id']}", json={}).status_code == 422
    assert (
        client.patch(
            f"/api/v1/notes/{note['id']}", json={"unpin": True, "pinned_figure": "roc_curve"}
        ).status_code
        == 422
    )


def test_notes_are_bounded_by_the_projects_a_key_reaches(
    client: TestClient, engine: Engine
) -> None:
    project = client.post("/api/v1/projects", json={"name": "private"}).json()["id"]
    client.post("/api/v1/notes", json={"project_id": project, "body": "mine"})

    with create_session_factory(engine)() as session:
        _, token = create_key(session, "tests-outsider", "writer")
    outsider = {"Authorization": f"Bearer {token}"}

    assert client.get("/api/v1/notes", headers=outsider).json()["items"] == []
    assert (
        client.get("/api/v1/notes", params={"project_id": project}, headers=outsider).status_code
        == 403
    )
    refused = client.post(
        "/api/v1/notes", json={"project_id": project, "body": "yours now"}, headers=outsider
    )
    assert refused.status_code == 403


def test_a_reader_can_read_notes_but_not_write_them(client: TestClient, engine: Engine) -> None:
    project = client.post("/api/v1/projects", json={"name": "p"}).json()["id"]
    note = client.post("/api/v1/notes", json={"project_id": project, "body": "a thought"}).json()

    with create_session_factory(engine)() as session:
        _, token = create_key(session, "tests-reader", "reader")
        key = session.scalars(select(ApiKey).where(ApiKey.name == "tests-reader")).one()
        grant_project(session, key, UUID(project))
        session.commit()
    reading = {"Authorization": f"Bearer {token}"}

    assert client.get(f"/api/v1/notes/{note['id']}", headers=reading).status_code == 200
    assert (
        client.patch(
            f"/api/v1/notes/{note['id']}", json={"body": "changed"}, headers=reading
        ).status_code
        == 403
    )
    assert client.delete(f"/api/v1/notes/{note['id']}", headers=reading).status_code == 403


@pytest.fixture
def worker(engine: Engine, store: LocalObjectStore) -> Worker:
    return Worker(engine, store, n_jobs=1)


@pytest.fixture
def submit(
    client: TestClient,
    session: Session,
    store: LocalObjectStore,
    small_dataset: SyntheticDataset,
) -> Submit:
    project = client.post("/api/v1/projects", json={"name": "notes"}).json()["id"]
    job = register_dataset(session, store, small_dataset.manifest, as_uploads(small_dataset), 10**6)
    dataset = str(job.dataset_version_id)

    def run(**changes: Any) -> Any:
        body = {
            "project_id": project,
            "dataset_version_id": dataset,
            "kind": "biomarker_discovery",
            "config": {
                "label_column": "condition",
                "positive_class": "case",
                "negative_class": "control",
                "models": ["logistic_regression"],
                "cv_folds": 2,
                "forest_trees": 10,
                "bootstrap_samples": 100,
                "permutation_repeats": 5,
                "selected_features": 5,
                **changes,
            },
        }
        return client.post("/api/v1/runs", json=body)

    return run


def test_an_edited_note_keeps_what_it_said_before(client: TestClient) -> None:
    """A notebook is a record of reasoning, so the reading someone abandoned is kept too."""
    project = client.post("/api/v1/projects", json={"name": "two readings"}).json()["id"]
    note = client.post(
        "/api/v1/notes",
        json={"project_id": project, "body": "Looks like a batch effect."},
    ).json()

    assert client.get(f"/api/v1/notes/{note['id']}/revisions").json()["total"] == 0

    client.patch(f"/api/v1/notes/{note['id']}", json={"body": "It survives the correction."})
    client.patch(f"/api/v1/notes/{note['id']}", json={"body": "It survives in both cohorts."})

    history = client.get(f"/api/v1/notes/{note['id']}/revisions").json()
    assert history["total"] == 2
    # Newest replacement first: what the current words replaced, then what came before that.
    assert [item["body"] for item in history["items"]] == [
        "It survives the correction.",
        "Looks like a batch effect.",
    ]
    # The words it says now are the note itself, not a revision.
    current = client.get(f"/api/v1/notes/{note['id']}").json()["body"]
    assert current == "It survives in both cohorts."
    assert current not in [item["body"] for item in history["items"]]


def test_moving_a_pin_is_a_change_worth_keeping(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    run = client.get(f"/api/v1/runs/{submit().json()['id']}").json()
    worker.run_next()
    note = client.post(
        "/api/v1/notes",
        json={
            "project_id": run["project_id"],
            "run_id": run["id"],
            "body": "The separation is in the volcano.",
            "pinned_figure": "volcano",
        },
    ).json()

    client.patch(f"/api/v1/notes/{note['id']}", json={"pinned_figure": "feature_distributions"})

    history = client.get(f"/api/v1/notes/{note['id']}/revisions").json()["items"]
    assert [item["pinned_figure"] for item in history] == ["volcano"]
    # What a note was pinned to is part of what it said, so the words are kept beside it.
    assert history[0]["body"] == "The separation is in the volcano."


def test_deleting_a_note_takes_its_revisions_with_it(client: TestClient) -> None:
    project = client.post("/api/v1/projects", json={"name": "gone"}).json()["id"]
    note = client.post("/api/v1/notes", json={"project_id": project, "body": "first"}).json()
    client.patch(f"/api/v1/notes/{note['id']}", json={"body": "second"})
    assert client.delete(f"/api/v1/notes/{note['id']}").status_code == 204
    assert client.get(f"/api/v1/notes/{note['id']}/revisions").status_code == 404
