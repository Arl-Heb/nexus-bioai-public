"""Listing more rows must not take more queries."""

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, event
from sqlalchemy.orm import Session

from nexus.core.storage import LocalObjectStore
from nexus.datasets.service import register_dataset
from nexus.datasets.synthetic import SyntheticConfig, generate
from tests.conftest import as_uploads

pytestmark = pytest.mark.integration


@contextmanager
def counted() -> Iterator[list[str]]:
    """Every SQL statement in the block.

    Listen on the Engine class: the app builds its own engine, so listening on the fixture's counts
    zero.
    """
    statements: list[str] = []

    def record(
        connection: object,
        cursor: object,
        statement: str,
        parameters: object,
        context: object,
        executemany: bool,
    ) -> None:
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(Engine, "before_cursor_execute", record)


def register(session: Session, store: LocalObjectStore, first: int, last: int) -> None:
    for index in range(first, last):
        dataset = generate(
            SyntheticConfig(
                dataset_id=f"set{index}",
                subjects=8,
                features=12,
                informative_features=2,
                cohort_seed=index,
            )
        )
        register_dataset(session, store, dataset.manifest, as_uploads(dataset), 10**6)
    session.commit()


def test_listing_datasets_costs_the_same_queries_whatever_the_page_holds(
    client: TestClient, session: Session, store: LocalObjectStore
) -> None:
    register(session, store, 0, 1)
    with counted() as one:
        assert client.get("/api/v1/datasets").json()["total"] == 1
    register(session, store, 1, 10)
    with counted() as ten:
        assert client.get("/api/v1/datasets").json()["total"] == 10
    # Each dataset carries a version and its files, which a naive serialisation would fetch one
    # dataset at a time. The eager load keeps the count flat.
    assert one
    assert len(ten) == len(one)


def test_listing_runs_costs_the_same_queries_whatever_the_page_holds(
    client: TestClient, session: Session, store: LocalObjectStore
) -> None:
    register(session, store, 0, 1)
    project = client.post("/api/v1/projects", json={"name": "p"}).json()["id"]
    version = client.get("/api/v1/datasets/set0").json()["versions"][0]["id"]

    def submit(seed: int) -> None:
        body = {
            "project_id": project,
            "dataset_version_id": version,
            "kind": "biomarker_discovery",
            "config": {"label_column": "condition", "positive_class": "case",
                       "negative_class": "control", "seed": seed},
        }  # fmt: skip
        assert client.post("/api/v1/runs", json=body).status_code == 202

    for index in range(2):
        submit(index)
    with counted() as few:
        assert client.get("/api/v1/runs").json()["total"] == 2
    for index in range(8):
        submit(100 + index)
    with counted() as many:
        assert client.get("/api/v1/runs").json()["total"] == 10
    assert few
    assert len(many) == len(few)
