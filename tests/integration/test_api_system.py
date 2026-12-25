from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.orm import Session

from apps.api.main import create_app
from nexus.core.config import Settings
from nexus.core.database import SCHEMA_REVISION

pytestmark = pytest.mark.integration


@pytest.fixture
def offline_client(tmp_path: Path) -> TestClient:
    """An application whose database refuses connections."""
    settings = Settings(
        database_url=SecretStr("postgresql+psycopg://nexus:hunter2@127.0.0.1:1/nexus"),
        allowed_hosts=["testserver"],
        object_storage_path=tmp_path,
    )
    return TestClient(create_app(settings), raise_server_exceptions=False)


def test_health_and_readiness(client: TestClient) -> None:
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert client.get("/api/v1/ready").json()["status"] == "ready"


def test_health_works_without_a_database_but_readiness_does_not(
    offline_client: TestClient,
) -> None:
    assert offline_client.get("/api/v1/health").status_code == 200
    response = offline_client.get("/api/v1/ready")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "database_unavailable"
    assert "hunter2" not in response.text


def test_readiness_detects_an_outdated_schema(client: TestClient, session: Session) -> None:
    session.execute(text("UPDATE alembic_version SET version_num = '0001'"))
    session.commit()
    try:
        response = client.get("/api/v1/ready")
    finally:
        session.execute(
            text("UPDATE alembic_version SET version_num = :revision"),
            {"revision": SCHEMA_REVISION},
        )
        session.commit()
    assert response.status_code == 503
    assert "alembic upgrade head" in response.json()["error"]["message"]


def test_openapi_documents_every_route(client: TestClient) -> None:
    paths = client.get("/api/v1/openapi.json").json()["paths"]
    assert {"/api/v1/health", "/api/v1/datasets", "/api/v1/runs/{run_id}/results"} <= set(paths)


# Walking the document rather than naming the routes, so one added later is covered.
def test_every_query_parameter_says_what_it_does(client: TestClient) -> None:
    paths = client.get("/api/v1/openapi.json").json()["paths"]
    bare = [
        f"{verb.upper()} {path} ?{parameter['name']}"
        for path, methods in paths.items()
        for verb, spec in methods.items()
        for parameter in spec.get("parameters", [])
        if parameter["in"] == "query" and not parameter.get("description")
    ]
    assert not bare


def test_a_page_size_the_route_defaults_to_is_a_page_size_it_accepts(client: TestClient) -> None:
    """A default above the stated maximum is a contract that answers 422 to its own example."""
    paths = client.get("/api/v1/openapi.json").json()["paths"]
    checked = 0
    for path, methods in paths.items():
        for verb, spec in methods.items():
            for parameter in spec.get("parameters", []):
                schema = parameter.get("schema", {})
                if "default" not in schema or "maximum" not in schema:
                    continue
                checked += 1
                assert schema["default"] <= schema["maximum"], f"{verb.upper()} {path}"
                assert schema["default"] >= schema.get("minimum", 0), f"{verb.upper()} {path}"
    assert checked > 10


def test_compute_report(client: TestClient) -> None:
    report = client.get("/api/v1/system/compute").json()
    assert report["cpu_count"] >= 1
    assert report["device"] in {"cpu", "cuda"}


def test_unknown_routes_use_the_error_format(client: TestClient) -> None:
    response = client.get("/api/v1/nothing", headers={"X-Request-ID": "trace-1"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
    assert response.json()["error"]["request_id"] == "trace-1"
    assert response.headers["X-Request-ID"] == "trace-1"


def test_unsafe_request_ids_are_replaced(client: TestClient) -> None:
    response = client.get("/api/v1/health", headers={"X-Request-ID": 'a"b{}'})
    assert response.headers["X-Request-ID"] != 'a"b{}'


def test_crashes_are_reported_without_details(client: TestClient) -> None:
    @client.app.get("/crash")  # type: ignore[attr-defined, untyped-decorator]
    def crash() -> None:
        raise RuntimeError("secret detail")

    response = client.get("/crash")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert response.json()["error"]["request_id"] == response.headers["X-Request-ID"]
    assert "secret" not in response.text


def test_validation_errors_do_not_echo_input(client: TestClient) -> None:
    response = client.post("/api/v1/projects", json={"name": "", "patient": "Jane"})
    assert response.status_code == 422
    fields = {item["field"] for item in response.json()["error"]["details"]}
    assert fields == {"body.name", "body.patient"}
    assert "Jane" not in response.text


def test_unknown_hosts_are_refused(client: TestClient) -> None:
    assert client.get("/api/v1/health", headers={"Host": "evil.example"}).status_code == 400


@pytest.mark.parametrize(
    ("origin", "status"),
    [
        ("http://evil.example", 403),
        ("null", 403),
        ("http://testserver", 201),
        ("http://frontend.example", 201),
        (None, 201),
    ],
)
def test_writes_from_other_websites_are_refused(
    client: TestClient, origin: str | None, status: int
) -> None:
    headers = {"Origin": origin} if origin else {}
    response = client.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    assert response.status_code == status


def test_cors_headers_only_for_configured_origins(client: TestClient) -> None:
    allowed = client.get("/api/v1/health", headers={"Origin": "http://frontend.example"})
    assert allowed.headers["access-control-allow-origin"] == "http://frontend.example"
    refused = client.get("/api/v1/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in refused.headers


def test_projects_are_listed_newest_first(client: TestClient) -> None:
    for name in ("first", "second"):
        assert client.post("/api/v1/projects", json={"name": name}).status_code == 201
    page = client.get("/api/v1/projects", params={"limit": 1}).json()
    assert page["total"] == 2
    assert [item["name"] for item in page["items"]] == ["second"]
    url = f"/api/v1/projects/{page['items'][0]['id']}"
    assert client.get(url).json()["name"] == "second"
