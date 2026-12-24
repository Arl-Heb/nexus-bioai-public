import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from apps.api.main import create_app
from nexus.accounts.service import create_key
from nexus.core.config import Settings
from nexus.core.database import create_session_factory
from nexus.core.errors import ConflictError, QuotaExceededError
from nexus.core.storage import LocalObjectStore
from nexus.datasets.manifest import Modality
from nexus.datasets.service import (
    _VALIDATORS,
    get_dataset,
    list_ingestion_jobs,
    register_dataset,
    stored_bytes,
    verified_files,
)
from nexus.datasets.synthetic import MATRIX_NAME, SyntheticConfig, SyntheticDataset, generate
from tests.conftest import as_uploads

pytestmark = pytest.mark.integration
URL = "/api/v1/datasets"


def post(
    client: TestClient,
    dataset: SyntheticDataset,
    url: str = URL,
    replace: dict[str, bytes] | None = None,
    **changes: Any,
) -> Any:
    manifest = {**dataset.manifest.model_dump(mode="json"), **changes}
    contents = {name: stream.read() for name, stream in as_uploads(dataset).items()}
    contents.update(replace or {})
    files = [("files", (name, content)) for name, content in contents.items()]
    return client.post(url, data={"manifest": json.dumps(manifest)}, files=files)


def test_registration_stores_metadata_and_checksums(
    client: TestClient, small_dataset: SyntheticDataset
) -> None:
    response = post(client, small_dataset)
    assert response.status_code == 201, response.text
    assert response.json()["status"] == "succeeded"
    detail = client.get(f"{URL}/small").json()
    (version,) = detail["versions"]
    assert version["id"] == response.json()["dataset_version_id"]
    assert version["summary"]["sample_count"] == 40
    assert version["manifest"]["source"]["repository"] == "synthetic"
    assert all(len(file["sha256"]) == 64 for file in version["files"])
    assert "storage_key" not in json.dumps(detail)


def test_invalid_data_is_rejected_with_reasons_and_recorded(
    client: TestClient, small_dataset: SyntheticDataset
) -> None:
    response = post(client, small_dataset, replace={MATRIX_NAME: b"id,g1\nX,-1\n"})
    assert response.status_code == 422
    reasons = {item["code"] for item in response.json()["error"]["details"]}
    assert {"negative_values", "samples_without_metadata", "sample_count"} <= reasons
    (job,) = client.get("/api/v1/ingestion-jobs", params={"dataset": "small"}).json()["items"]
    assert job["status"] == "rejected"
    assert {item["code"] for item in job["issues"]} == reasons
    assert client.get(f"/api/v1/ingestion-jobs/{job['id']}").json() == job
    assert client.get(f"{URL}/small").status_code == 404


def test_upload_must_match_the_manifest(
    client: TestClient, small_dataset: SyntheticDataset
) -> None:
    extra = post(client, small_dataset, replace={"extra.csv": b"x"})
    assert "do not match the manifest" in extra.json()["error"]["message"]
    files = small_dataset.manifest.model_dump(mode="json")["files"]
    files[0]["sha256"] = "0" * 64
    wrong_checksum = post(client, small_dataset, files=files)
    assert "checksum" in wrong_checksum.json()["error"]["message"]


def test_every_modality_has_a_validator() -> None:
    """A modality with no validator is refused at registration, so none may be left out."""
    assert set(_VALIDATORS) == set(Modality)


def test_a_modality_without_a_validator_is_refused(
    client: TestClient, small_dataset: SyntheticDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(_VALIDATORS, Modality.TRANSCRIPTOMICS)
    response = post(client, small_dataset)
    assert response.status_code == 422
    assert "No validator" in response.json()["error"]["message"]


def test_malformed_manifest_names_the_field(
    client: TestClient, small_dataset: SyntheticDataset
) -> None:
    response = post(client, small_dataset, dataset_id="../x")
    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["field"] == "manifest.dataset_id"


def test_oversized_files_and_requests_are_refused(
    client: TestClient, small_dataset: SyntheticDataset
) -> None:
    too_large_file = post(client, small_dataset, replace={MATRIX_NAME: b"x" * 2_000_001})
    assert too_large_file.status_code == 422
    too_large_request = post(client, small_dataset, replace={MATRIX_NAME: b"x" * 6_000_000})
    assert too_large_request.status_code == 413
    assert too_large_request.json()["error"]["code"] == "content_too_large"
    too_large_json = client.post("/api/v1/projects", content=b" " * 1_100_000)
    assert too_large_json.status_code == 413


def test_versions_accumulate_and_identical_content_is_refused(
    client: TestClient, small_dataset: SyntheticDataset
) -> None:
    assert post(client, small_dataset).status_code == 201
    assert post(client, small_dataset).status_code == 409
    versions = f"{URL}/small/versions"
    assert "identical to version 1" in post(client, small_dataset, versions).text
    changed = generate(SyntheticConfig(dataset_id="small", subjects=20, features=30, cohort_seed=9))
    assert post(client, changed, versions).status_code == 201
    history = client.get(f"{URL}/small").json()["versions"]
    assert [item["version"] for item in history] == [1, 2]
    assert history[0]["summary"]["sample_count"] == 40
    assert post(client, small_dataset, f"{URL}/other/versions").status_code == 422
    assert post(client, changed, f"{URL}/none/versions", dataset_id="none").status_code == 404


def test_filters(client: TestClient, small_dataset: SyntheticDataset) -> None:
    post(client, small_dataset)

    def total(**query: str) -> int:
        count: int = client.get(URL, params=query).json()["total"]
        return count

    assert total() == total(search="SMALL") == total(organism="Synthetic") == 1
    assert total(modality="transcriptomics", repository="synthetic") == 1
    # A percent sign is an ordinary character, not a wildcard.
    assert total(search="%") == total(organism="human") == total(search="' OR 1=1 --") == 0
    assert client.get(URL, params={"modality": "x"}).status_code == 422
    assert client.get(URL, params={"limit": 101}).status_code == 422


@pytest.mark.parametrize("table", ["dataset_versions", "dataset_files"])
def test_registered_versions_cannot_be_changed_in_the_database(
    session: Session, store: LocalObjectStore, small_dataset: SyntheticDataset, table: str
) -> None:
    register_dataset(session, store, small_dataset.manifest, as_uploads(small_dataset), 10**6)
    with pytest.raises(IntegrityError, match="immutable"):
        session.execute(text(f"DELETE FROM {table}"))  # noqa: S608
    session.rollback()
    version = get_dataset(session, "small").versions[0]
    assert len(verified_files(store, version)) == 2


def test_unexpected_errors_mark_the_job_as_failed(
    client: TestClient, small_dataset: SyntheticDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*_: Any) -> None:
        raise RuntimeError("disk on fire")

    monkeypatch.setattr("nexus.datasets.service._find_or_create", explode)
    assert post(client, small_dataset).status_code == 500
    (job,) = client.get("/api/v1/ingestion-jobs").json()["items"]
    assert job["status"] == "failed"
    assert "fire" not in job["error"]


def test_concurrent_registrations_create_one_dataset(
    engine: Engine, store: LocalObjectStore
) -> None:
    sessions = create_session_factory(engine)
    base = {"dataset_id": "race", "subjects": 8, "features": 10, "informative_features": 0}

    def register(seed: int, new: bool = False) -> str:
        data = generate(SyntheticConfig(**base, cohort_seed=seed))
        with sessions() as session:
            try:
                register_dataset(
                    session, store, data.manifest, as_uploads(data), 10**6, new_version=new
                )
            except ConflictError:
                return "conflict"
            return "created"

    with ThreadPoolExecutor(4) as pool:
        first = list(pool.map(register, range(4)))
        assert sorted(first) == ["conflict"] * 3 + ["created"]
        later = list(pool.map(lambda seed: register(seed, new=True), range(10, 14)))
    assert later == ["created"] * 4
    with sessions() as session:
        versions = get_dataset(session, "race").versions
        assert [version.version for version in versions] == [1, 2, 3, 4, 5]


def test_a_dataset_past_the_storage_ceiling_is_refused(
    session: Session, store: LocalObjectStore, small_dataset: SyntheticDataset
) -> None:
    with pytest.raises(QuotaExceededError, match="ceiling"):
        register_dataset(
            session, store, small_dataset.manifest, as_uploads(small_dataset), 10**6, quota_bytes=10
        )
    assert stored_bytes(session) == 0
    (job,) = list_ingestion_jobs(session, None, 10, 0)[0]
    assert job.status == "rejected"


def test_the_ceiling_counts_what_is_already_stored(
    session: Session, store: LocalObjectStore, small_dataset: SyntheticDataset
) -> None:
    register_dataset(session, store, small_dataset.manifest, as_uploads(small_dataset), 10**6)
    used = stored_bytes(session)
    assert used > 0
    other = generate(
        SyntheticConfig(dataset_id="second", subjects=8, features=10, informative_features=0)
    )
    with pytest.raises(QuotaExceededError):
        register_dataset(
            session, store, other.manifest, as_uploads(other), 10**6, quota_bytes=used + 1
        )
    assert stored_bytes(session) == used


def test_registering_the_same_content_again_costs_nothing(
    session: Session, store: LocalObjectStore, small_dataset: SyntheticDataset
) -> None:
    register_dataset(session, store, small_dataset.manifest, as_uploads(small_dataset), 10**6)
    used = stored_bytes(session)
    renamed = small_dataset.manifest.model_copy(update={"dataset_id": "copy"})
    register_dataset(
        session, store, renamed, as_uploads(small_dataset), 10**6, quota_bytes=used + 1
    )
    assert stored_bytes(session) == used


def test_storage_usage_is_reported(client: TestClient, small_dataset: SyntheticDataset) -> None:
    assert post(client, small_dataset).status_code == 201
    usage = client.get("/api/v1/system/storage").json()
    assert usage["used_bytes"] > 0
    assert usage["quota_bytes"] is None or usage["quota_bytes"] >= usage["used_bytes"]


def test_the_api_reports_a_full_store_as_507(
    settings: Settings, engine: Engine, small_dataset: SyntheticDataset
) -> None:
    tight = settings.model_copy(update={"storage_quota_bytes": 100})
    with TestClient(create_app(tight), raise_server_exceptions=False) as client:
        client.headers["Authorization"] = f"Bearer {_admin_key(engine)}"
        response = post(client, small_dataset)
    assert response.status_code == 507
    assert response.json()["error"]["code"] == "storage_quota_exceeded"
    usage = {"used_bytes": 0, "quota_bytes": 100, "remaining_bytes": 100}
    with TestClient(create_app(tight), raise_server_exceptions=False) as client:
        client.headers["Authorization"] = f"Bearer {_admin_key(engine)}"
        assert client.get("/api/v1/system/storage").json() == usage


def _admin_key(engine: Engine) -> str:
    with create_session_factory(engine)() as session:
        _, token = create_key(session, f"quota-{uuid4().hex[:8]}", "admin")
    return token
