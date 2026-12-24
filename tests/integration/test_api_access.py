"""Who may reach the API: no key, the wrong role, and a key scoped to one project."""

from collections.abc import Callable
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from apps.api.main import create_app
from nexus.accounts.service import create_key
from nexus.core.config import Settings
from nexus.core.database import create_session_factory

pytestmark = pytest.mark.integration

TokenFactory = Callable[..., str]


@pytest.fixture
def token(engine: Engine) -> TokenFactory:
    """Make a key of a given role, optionally scoped to some projects."""

    def make(name: str, role: str, *project_ids: str) -> str:
        with create_session_factory(engine)() as session:
            _, value = create_key(
                session,
                name,
                role,  # type: ignore[arg-type]
                project_ids=[UUID(p) for p in project_ids],
            )
        return value

    return make


def as_key(client: TestClient, value: str) -> TestClient:
    client.headers["Authorization"] = f"Bearer {value}"
    return client


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/v1/projects"),
        ("post", "/api/v1/projects"),
        ("get", "/api/v1/datasets"),
        ("get", "/api/v1/runs"),
        ("get", "/api/v1/engines"),
        ("get", "/api/v1/system/compute"),
        ("get", "/api/v1/api-keys"),
    ],
)
def test_endpoints_refuse_a_request_with_no_key(
    anonymous_client: TestClient, method: str, path: str
) -> None:
    response = anonymous_client.request(method, path, json={"name": "p"})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "authentication_required"
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize("path", ["/api/v1/health", "/api/v1/ready"])
def test_the_probes_stay_open(anonymous_client: TestClient, path: str) -> None:
    assert anonymous_client.get(path).status_code == 200


def test_a_wrong_key_is_refused(anonymous_client: TestClient) -> None:
    response = as_key(anonymous_client, "nxs_not-a-key").get("/api/v1/projects")
    assert response.status_code == 401


def test_a_reader_cannot_write(anonymous_client: TestClient, token: TokenFactory) -> None:
    response = as_key(anonymous_client, token("r", "reader")).post(
        "/api/v1/projects", json={"name": "p"}
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "permission_denied"
    assert "needs a writer key" in response.json()["error"]["message"]


def test_a_writer_cannot_manage_keys(anonymous_client: TestClient, token: TokenFactory) -> None:
    response = as_key(anonymous_client, token("w", "writer")).get("/api/v1/api-keys")
    assert response.status_code == 403


def test_a_writer_reaches_only_the_project_it_created(
    client: TestClient, anonymous_client: TestClient, token: TokenFactory
) -> None:
    mine = client.post("/api/v1/projects", json={"name": "mine"}).json()["id"]
    theirs = client.post("/api/v1/projects", json={"name": "theirs"}).json()["id"]
    writer = TestClient(anonymous_client.app, raise_server_exceptions=False)
    as_key(writer, token("w", "writer", mine))

    assert writer.get(f"/api/v1/projects/{mine}").status_code == 200
    assert writer.get(f"/api/v1/projects/{theirs}").status_code == 403
    listed = writer.get("/api/v1/projects").json()
    assert [item["id"] for item in listed["items"]] == [mine]
    assert listed["total"] == 1
    assert writer.get("/api/v1/runs", params={"project_id": theirs}).status_code == 403


def test_creating_a_project_grants_it_to_the_creating_key(
    anonymous_client: TestClient, token: TokenFactory
) -> None:
    writer = as_key(anonymous_client, token("w", "writer"))
    created = writer.post("/api/v1/projects", json={"name": "fresh"}).json()["id"]
    assert writer.get(f"/api/v1/projects/{created}").status_code == 200


def test_an_administrator_manages_keys_over_the_api(client: TestClient) -> None:
    project = client.post("/api/v1/projects", json={"name": "p"}).json()["id"]
    created = client.post(
        "/api/v1/api-keys",
        json={"name": "api-made", "role": "reader", "project_ids": [project]},
    )
    assert created.status_code == 201
    body = created.json()
    assert body["token"].startswith("nxs_")
    assert body["projects"] == [project]

    listed = client.get("/api/v1/api-keys").json()
    assert "api-made" in [key["name"] for key in listed]
    assert all("token" not in key for key in listed)

    revoked = client.delete(f"/api/v1/api-keys/{body['id']}")
    assert revoked.status_code == 200
    assert revoked.json()["revoked_at"] is not None

    reader = TestClient(client.app, raise_server_exceptions=False)
    as_key(reader, body["token"])
    assert reader.get("/api/v1/projects").status_code == 401


def test_an_administrator_can_grant_a_project_to_a_key(client: TestClient) -> None:
    project = client.post("/api/v1/projects", json={"name": "p"}).json()["id"]
    key = client.post("/api/v1/api-keys", json={"name": "late", "role": "reader"}).json()
    reader = TestClient(client.app, raise_server_exceptions=False)
    as_key(reader, key["token"])
    assert reader.get(f"/api/v1/projects/{project}").status_code == 403

    granted = client.post(f"/api/v1/api-keys/{key['id']}/projects/{project}")
    assert granted.status_code == 204
    assert reader.get(f"/api/v1/projects/{project}").status_code == 200


def limited_client(base: Settings, per_minute: int, burst: int) -> TestClient:
    limited = base.model_copy(
        update={"rate_limit_per_minute": per_minute, "rate_limit_burst": burst}
    )
    return TestClient(create_app(limited), raise_server_exceptions=False)


def test_a_caller_past_its_allowance_is_refused(settings: Settings, engine: Engine) -> None:
    with limited_client(settings, 60, 2) as client:
        client.headers["Authorization"] = "Bearer nxs_whatever"
        assert [client.get("/api/v1/projects").status_code for _ in range(2)] == [401, 401]
        response = client.get("/api/v1/projects")
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "rate_limited"
    assert int(response.headers["Retry-After"]) >= 1


def test_the_probes_are_never_rate_limited(settings: Settings, engine: Engine) -> None:
    with limited_client(settings, 60, 1) as client:
        assert client.get("/api/v1/projects").status_code == 401
        assert client.get("/api/v1/projects").status_code == 429
        assert [client.get("/api/v1/health").status_code for _ in range(5)] == [200] * 5


def test_two_keys_have_separate_allowances(
    settings: Settings, engine: Engine, token: TokenFactory
) -> None:
    first, second = token("one", "reader"), token("two", "reader")
    with limited_client(settings, 60, 1) as client:
        assert as_key(client, first).get("/api/v1/projects").status_code == 200
        assert as_key(client, first).get("/api/v1/projects").status_code == 429
        assert as_key(client, second).get("/api/v1/projects").status_code == 200


def test_the_limit_can_be_turned_off(settings: Settings, engine: Engine) -> None:
    with limited_client(settings, 0, 1) as client:
        assert [client.get("/api/v1/health").status_code for _ in range(5)] == [200] * 5
        assert client.get("/api/v1/projects").status_code == 401
        assert client.get("/api/v1/projects").status_code == 401
