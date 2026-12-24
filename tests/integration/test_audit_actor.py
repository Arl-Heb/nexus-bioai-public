"""The audit log names the key behind a change, and reads when the install asks for them."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from apps.api.main import create_app
from nexus.accounts.models import ApiKey
from nexus.accounts.service import create_key
from nexus.core.audit import AuditEvent, acting_as, current_actor
from nexus.core.config import Settings
from nexus.core.database import create_session_factory
from nexus.datasets.synthetic import SyntheticDataset
from nexus.projects.service import create_project
from tests.integration.test_datasets import post

pytestmark = pytest.mark.integration


def events(session: Session) -> list[AuditEvent]:
    return list(session.scalars(select(AuditEvent).order_by(AuditEvent.created_at)))


def test_a_change_made_over_the_api_names_the_key(client: TestClient, session: Session) -> None:
    client.post("/api/v1/projects", json={"name": "named"})
    created = [event for event in events(session) if event.action == "project.created"]
    assert len(created) == 1
    assert created[0].actor_api_key_id is not None
    key = session.get(ApiKey, created[0].actor_api_key_id)
    assert key is not None
    assert key.name == "tests-admin"


def test_two_keys_are_told_apart(
    settings: Settings, engine: Engine, session: Session, client: TestClient
) -> None:
    with create_session_factory(engine)() as other:
        key, token = create_key(other, "second", "writer")
    with TestClient(create_app(settings), raise_server_exceptions=False) as second:
        second.headers["Authorization"] = f"Bearer {token}"
        theirs = second.post("/api/v1/projects", json={"name": "theirs"}).json()["id"]
    mine = client.post("/api/v1/projects", json={"name": "mine"}).json()["id"]
    actors = {
        str(event.entity_id): event.actor_api_key_id
        for event in events(session)
        if event.action == "project.created"
    }
    assert actors[theirs] == key.id
    assert actors[mine] is not None
    assert actors[mine] != key.id


def test_work_without_a_key_records_no_actor(session: Session) -> None:
    create_project(session, "from the command line")
    session.commit()
    assert [event.actor_api_key_id for event in events(session)] == [None]


def test_the_actor_is_cleared_after_the_request(client: TestClient) -> None:
    client.post("/api/v1/projects", json={"name": "p"})
    assert current_actor() is None


def test_acting_as_nests(session: Session) -> None:
    key, _ = create_key(session, "outer", "writer")
    with acting_as(key.id):
        assert current_actor() == key.id
        with acting_as(None):
            assert current_actor() is None
        assert current_actor() == key.id
    assert current_actor() is None


def auditing_reads(settings: Settings, on: bool) -> TestClient:
    return TestClient(
        create_app(settings.model_copy(update={"audit_reads": on})),
        raise_server_exceptions=False,
    )


@pytest.mark.parametrize("on", [False, True])
def test_reads_are_recorded_only_when_asked_for(
    settings: Settings,
    engine: Engine,
    session: Session,
    small_dataset: SyntheticDataset,
    on: bool,
) -> None:
    with create_session_factory(engine)() as other:
        key, token = create_key(other, "an-admin", "admin")
    with auditing_reads(settings, on) as client:
        client.headers["Authorization"] = f"Bearer {token}"
        assert post(client, small_dataset).status_code == 201
        assert client.get("/api/v1/datasets/small").status_code == 200
    reads = [event for event in events(session) if event.action == "dataset.read"]
    if not on:
        assert reads == []
        return
    assert len(reads) == 1
    assert reads[0].actor_api_key_id == key.id
    assert reads[0].details == {"slug": "small"}
    assert reads[0].request_id is not None
