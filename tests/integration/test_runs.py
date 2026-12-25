import json
import os
import shutil
import zipfile
from collections.abc import Callable
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
import skops.io
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from nexus.accounts.service import create_key
from nexus.connectors.pubmed import TABLE_NAME as RECORD_TABLE_NAME
from nexus.connectors.pubmed import PubMedQuery, fetch
from nexus.core.audit import AuditEvent
from nexus.core.database import create_session_factory
from nexus.core.errors import StorageError
from nexus.core.storage import LocalObjectStore
from nexus.datasets.service import register_dataset
from nexus.datasets.synthetic import SyntheticConfig, SyntheticDataset, generate
from nexus.datasets.synthetic_compounds import (
    TABLE_NAME as COMPOUND_TABLE_NAME,
)
from nexus.datasets.synthetic_compounds import (
    SyntheticCompoundConfig,
    generate_compounds,
)
from nexus.datasets.synthetic_images import METADATA_NAME as IMAGE_METADATA_NAME
from nexus.datasets.synthetic_images import SyntheticImageConfig, generate_images
from nexus.datasets.synthetic_microbiome import METADATA_NAME as TAXON_METADATA_NAME
from nexus.datasets.synthetic_microbiome import (
    TABLE_NAME,
    SyntheticMicrobiomeConfig,
    generate_microbiome,
)
from nexus.datasets.synthetic_proteins import (
    FASTA_NAME,
    SyntheticProteinConfig,
    generate_proteins,
)
from nexus.datasets.synthetic_structures import SyntheticStructureConfig, generate_structures
from nexus.engines.biomarkers.training import BiomarkerDiscoveryEngine
from nexus.experiments.model_store import load_model
from nexus.experiments.models import AnalysisRun, ModelRecord
from nexus.experiments.worker import Worker
from tests.conftest import as_uploads
from tests.unit.test_pubmed import service as pubmed_service

pytestmark = pytest.mark.integration

FAST: dict[str, Any] = {
    "label_column": "condition",
    "positive_class": "case",
    "negative_class": "control",
    "models": ["logistic_regression", "random_forest"],
    "cv_folds": 3,
    "forest_trees": 10,
    "bootstrap_samples": 100,
    "permutation_repeats": 5,
    "selected_features": 5,
    "subgroup_columns": ["batch"],
    "categorical_covariates": ["batch"],
}
Submit = Callable[..., Any]


@pytest.fixture
def worker(engine: Engine, store: LocalObjectStore) -> Worker:
    return Worker(engine, store, n_jobs=1)


@pytest.fixture
def register(session: Session, store: LocalObjectStore) -> Callable[[SyntheticDataset], str]:
    def run(dataset: SyntheticDataset) -> str:
        job = register_dataset(session, store, dataset.manifest, as_uploads(dataset), 10**6)
        return str(job.dataset_version_id)

    return run


@pytest.fixture
def submit(
    client: TestClient,
    register: Callable[[SyntheticDataset], str],
    small_dataset: SyntheticDataset,
) -> Submit:
    project = client.post("/api/v1/projects", json={"name": "p"}).json()["id"]
    dataset = register(small_dataset)

    def run(kind: str = "biomarker_discovery", /, **changes: Any) -> Any:
        body = {
            "project_id": changes.pop("project_id", project),
            "dataset_version_id": changes.pop("dataset_version_id", dataset),
            "kind": changes.pop("kind", kind),
            "config": changes.pop("config", FAST | changes),
        }
        return client.post("/api/v1/runs", json=body)

    return run


def test_the_first_research_milestone(
    client: TestClient,
    submit: Submit,
    worker: Worker,
    register: Callable[[SyntheticDataset], str],
    session: Session,
) -> None:
    """Project, dataset, analysis, results, report, then validation on a second cohort."""
    submitted = submit()
    assert submitted.status_code == 202, submitted.text
    url = f"/api/v1/runs/{submitted.json()['id']}"
    assert submitted.json()["status"] == "queued"
    assert client.get(f"{url}/results").status_code == 409

    assert str(worker.run_next()) == submitted.json()["id"]
    run = client.get(url).json()
    assert run["status"] == "succeeded", run["error"]
    # Defaults are stored, so the run stays reproducible if they change.
    assert run["config"]["seed"] == 0

    results = client.get(f"{url}/results").json()
    provenance = results["provenance"]
    assert provenance["dataset"]["version"] == 1
    assert {len(file["sha256"]) for file in provenance["dataset"]["files"]} == {64}
    assert provenance["environment"]["packages"]["scikit-learn"]
    assert results["result"]["models"][0]["held_out"]["auroc"] > 0.8
    assert [model["is_primary"] for model in results["models"]].count(True) == 1

    report = client.get(f"{url}/report")
    assert report.headers["content-disposition"].startswith("attachment")
    assert "not clinically validated" in report.text
    assert "## Limitations" in report.text
    # The curves a figure needs are in the result, and the sweep is in the report for a reader.
    held_out = results["result"]["models"][0]["held_out"]
    assert len(held_out["roc_curve"]) > 5
    assert len(held_out["precision_recall_curve"]) > 5
    assert held_out["distinct_thresholds"] >= len(held_out["roc_curve"]) - 1
    figures = client.get(f"{url}/figures").json()
    keys = [figure["key"] for figure in figures["figures"]]
    # No calibration here: the held-out set of this small run is below the 20 samples the
    # calibration curve needs, and a figure is offered only where the numbers exist.
    assert keys == [
        "roc_curve",
        "precision_recall_curve",
        "confusion_matrix",
        "feature_importance",
        "volcano",
        "projection_by_groups",
        "projection_by_batches",
        "heatmap",
        "feature_distributions",
        "group_balance",
        "sample_quality",
    ]
    # The data travels inside the specification, so a caller needs nothing else to draw it.
    assert figures["figures"][0]["spec"]["data"]["values"]

    # Each figure can be carried away: as the specification, as the rows behind it, and as a
    # picture. The report names them all, so a reader months later knows what the run drew.
    assert "## Figures" in report.text
    for key in keys:
        assert f"/api/v1/runs/{url.rsplit('/', 1)[-1]}/figures/{key}." in report.text
    rows = client.get(f"{url}/figures/volcano.csv")
    assert rows.status_code == 200
    assert rows.headers["content-type"].startswith("text/csv")
    header, first = rows.text.splitlines()[:2]
    # The columns are the figure's own labels, and the layer each row belongs to, so the file
    # reads the way the picture does rather than the way the result object is nested.
    assert header.split(",") == [
        "layer",
        "level",
        "Feature",
        "log2 fold change",
        "Significance",
        "q-value",
        "Significant",
        "Label",
        "Under",
    ]
    assert len(rows.text.splitlines()) > 20
    assert first
    drawing = client.get(f"{url}/figures/volcano.svg")
    assert drawing.status_code == 200
    assert drawing.text.startswith("<svg")
    assert client.get(f"{url}/figures/volcano.png").content[:4] == b"\x89PNG"
    specification = client.get(f"{url}/figures/volcano.vl.json").json()
    assert specification == next(
        figure["spec"] for figure in figures["figures"] if figure["key"] == "volcano"
    )
    assert client.get(f"{url}/figures/volcano.pdf").status_code == 404
    assert client.get(f"{url}/figures/nothing.svg").status_code == 404

    # Every tested feature is a file beside the result, not megabytes inside it.
    assert run["tables"] == ["differential"]
    table = client.get(f"{url}/tables/differential.csv")
    assert table.status_code == 200
    assert table.headers["content-type"].startswith("text/csv")
    header, *body = table.text.strip().splitlines()
    assert header.split(",")[0] == "feature_id"
    assert len(body) == results["result"]["differential"]["tested_features"]
    assert client.get(f"{url}/tables/nothing.csv").status_code == 404

    assert "### Choosing a threshold" in report.text
    assert "best balanced accuracy" in report.text

    primary = next(model for model in results["models"] if model["is_primary"])
    assert client.get(f"/api/v1/models/{primary['id']}").json() == primary
    second = generate(
        SyntheticConfig(
            dataset_id="second", subjects=30, features=30, informative_features=5,
            log2_fold_change=1.5, cohort_seed=2,
        )
    )  # fmt: skip
    validation = submit(
        "biomarker_external_validation",
        dataset_version_id=register(second),
        config={"model_id": primary["id"], "bootstrap_samples": 100},
    )
    worker.run_next()
    external = client.get(f"/api/v1/runs/{validation.json()['id']}/results").json()["result"]
    assert external["external"]["sample_count"] == 30
    assert external["external"]["auroc"] > 0.8

    card = client.get(f"/api/v1/models/{primary['id']}/card").text
    assert card.startswith(f"# Model card: {primary['name']}")
    assert "| second, version 1 |" in card
    assert "Prohibited uses: diagnosis" in card
    assert "batch = B1" in card
    other = next(model for model in results["models"] if not model["is_primary"])
    unvalidated = client.get(f"/api/v1/models/{other['id']}/card").text
    assert "No external validation" in unvalidated

    actions = session.scalars(select(AuditEvent.action).order_by(AuditEvent.created_at)).all()
    assert "project.created" in actions
    assert actions.count("run.succeeded") == 2


def test_rerun_reproduces_the_results(client: TestClient, submit: Submit, worker: Worker) -> None:
    original = submit().json()["id"]
    repeated = client.post(f"/api/v1/runs/{original}/rerun").json()
    assert repeated["rerun_of_id"] == original
    changed = submit(seed=1).json()["id"]
    for _ in range(3):
        assert worker.run_next()
    first, second = (
        client.get(f"/api/v1/runs/{run_id}/results").json()["result"]
        for run_id in (original, repeated["id"])
    )
    assert first == second

    comparison = client.get("/api/v1/runs/compare", params={"run_id": [original, changed]}).json()
    # The comparison carries a figure of the two runs side by side, on a metric both report.
    assert len(comparison["figures"]) == 1
    drawn = comparison["figures"][0]
    assert drawn["key"] == "run_comparison"
    assert {row["Run"] for row in drawn["spec"]["data"]["values"]} == {
        original[:8],
        changed[:8],
    }
    assert comparison["config_differences"] == {"seed": {original: 0, changed: 1}}
    assert comparison["same_dataset_version"] is True
    one = client.get("/api/v1/runs/compare", params={"run_id": [original]})
    assert one.status_code == 422


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"kind": "unknown"}, 422),
        ({"cv_folds": 1}, 422),
        ({"positive_class": "control"}, 422),
        ({"subgroup_columns": ["condition"]}, 422),
        ({"surprise": 1}, 422),
        ({"project_id": str(uuid4())}, 404),
        ({"dataset_version_id": str(uuid4())}, 404),
        ({"kind": "biomarker_external_validation", "config": {"model_id": str(uuid4())}}, 404),
    ],
)
def test_invalid_submissions_are_refused_at_once(
    submit: Submit, changes: dict[str, Any], status: int
) -> None:
    assert submit(**changes).status_code == status


def test_unusable_request_fails_with_a_reason(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    run_id = submit(label_column="nothing").json()["id"]
    worker.run_next()
    run = client.get(f"/api/v1/runs/{run_id}").json()
    assert run["status"] == "failed"
    assert run["error"]["code"] == "invalid_input"
    assert "nothing" in run["error"]["message"]
    assert client.get("/api/v1/runs", params={"status": "failed"}).json()["total"] == 1


def test_worker_survives_a_crash_and_hides_its_details(
    client: TestClient, submit: Submit, worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*_: Any) -> None:
        raise RuntimeError("secret detail")

    crashed, healthy = submit().json()["id"], submit().json()["id"]
    with monkeypatch.context() as patch:
        patch.setattr(BiomarkerDiscoveryEngine, "run", explode)
        worker.run_next()
    worker.run_next()
    error = client.get(f"/api/v1/runs/{crashed}").json()["error"]
    assert error["code"] == "internal_error"
    assert "secret" not in str(error)
    assert client.get(f"/api/v1/runs/{healthy}").json()["status"] == "succeeded"
    assert worker.run_next() is None


def test_validation_on_the_training_dataset_is_refused(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    run_id = submit().json()["id"]
    worker.run_next()
    model = client.get(f"/api/v1/runs/{run_id}/results").json()["models"][0]["id"]
    again = submit("biomarker_external_validation", config={"model_id": model}).json()["id"]
    worker.run_next()
    assert "independent" in client.get(f"/api/v1/runs/{again}").json()["error"]["message"]


def test_abandoned_runs_are_failed_but_active_ones_are_not(
    submit: Submit, worker: Worker, session: Session
) -> None:
    active, abandoned = UUID(submit().json()["id"]), UUID(submit().json()["id"])
    with worker._claim() as claimed:
        assert claimed == active
        session.execute(
            update(AnalysisRun).where(AnalysisRun.id == abandoned).values(status="running")
        )
        session.commit()
        assert worker.fail_abandoned() == [abandoned]
    # The claim ended without finishing the run, as if the worker had been killed.
    assert worker.fail_abandoned() == [active]


def test_two_workers_never_claim_the_same_run(submit: Submit, worker: Worker) -> None:
    first, second = submit().json()["id"], submit().json()["id"]
    with worker._claim() as a, worker._claim() as b, worker._claim() as c:
        assert [str(a), str(b), c] == [first, second, None]


def test_tampered_input_stops_the_run(
    client: TestClient, submit: Submit, worker: Worker, tmp_path: Path
) -> None:
    run_id = submit().json()["id"]
    for path in (tmp_path / "objects" / "sha256").rglob("*"):
        if path.is_file():
            path.chmod(0o600)
            path.write_bytes(path.read_bytes() + b"\n")
    worker.run_next()
    assert client.get(f"/api/v1/runs/{run_id}").json()["error"]["code"] == "storage_error"


@pytest.mark.parametrize("content", [os.system, os.path.join])
def test_models_with_unexpected_types_are_not_loaded(store: LocalObjectStore, content: Any) -> None:
    stored = store.put_bytes(skops.io.dumps(content))
    record = ModelRecord(id=uuid4(), storage_key=stored.key)
    with pytest.raises(StorageError, match="not allowed"):
        load_model(store, record)


def test_protein_workflow(
    client: TestClient, submit: Submit, worker: Worker, session: Session, store: LocalObjectStore
) -> None:
    proteins = generate_proteins(SyntheticProteinConfig(families=2, members=2, length=60))
    uploads = {FASTA_NAME: BytesIO(proteins.fasta.encode())}
    job = register_dataset(session, store, proteins.manifest, uploads, 10**6)
    version = str(job.dataset_version_id)
    page = client.get("/api/v1/datasets", params={"modality": "protein"}).json()
    assert page["items"][0]["versions"][0]["summary"]["sequence_count"] == 4

    # Each engine accepts only its own kind of data.
    assert submit(dataset_version_id=version).status_code == 422
    assert submit("protein_sequence_analysis", config={}).status_code == 422
    run = submit("protein_sequence_analysis", dataset_version_id=version, config={}).json()
    worker.run_next()
    results = client.get(f"/api/v1/runs/{run['id']}/results").json()
    assert len(results["result"]["clusters"]) == 2
    assert results["models"] == []
    assert results["provenance"]["environment"]["packages"]["biopython"]
    report = client.get(f"/api/v1/runs/{run['id']}/report").text
    assert "Nothing is experimentally confirmed" in report


def test_literature_workflow(
    client: TestClient, submit: Submit, worker: Worker, session: Session, store: LocalObjectStore
) -> None:
    """A corpus the PubMed connector produced, from a fake service, through to a report."""
    seen: list[Any] = []
    with pubmed_service(seen) as http:
        fetched = fetch(PubMedQuery(term="example query", dataset_id="pubmed-run"), http)
    uploads = {
        RECORD_TABLE_NAME: BytesIO(fetched.table.to_csv(index=False, lineterminator="\n").encode())
    }
    job = register_dataset(session, store, fetched.manifest, uploads, 10**6)
    version = str(job.dataset_version_id)
    page = client.get("/api/v1/datasets", params={"modality": "literature"}).json()
    assert page["items"][0]["versions"][0]["summary"]["record_count"] == 2

    assert submit("literature_profile").status_code == 422
    run = submit(
        "literature_profile",
        dataset_version_id=version,
        config={"minimum_term_count": 1},
    ).json()
    worker.run_next()
    body = client.get(f"/api/v1/runs/{run['id']}").json()
    assert body["status"] == "succeeded", body["error"]
    result = client.get(f"/api/v1/runs/{run['id']}/results").json()["result"]
    assert result["record_count"] == 2
    assert result["sources"] == ["PubMed"]
    assert len(result["citations"]) == 2
    report = client.get(f"/api/v1/runs/{run['id']}/report").text
    assert "Literature report" in report
    assert "Nothing here is a literature review" in report
    # Every identifier in the report came from the registered table.
    for identifier in fetched.table["record_id"]:
        assert identifier in report


def test_imaging_workflow(
    client: TestClient,
    submit: Submit,
    worker: Worker,
    session: Session,
    store: LocalObjectStore,
    tmp_path: Path,
) -> None:
    data = generate_images(SyntheticImageConfig(images=6, size=128, objects=8, extra_objects=4))
    data.write(tmp_path)
    uploads = {
        name: BytesIO((tmp_path / name).read_bytes())
        for name in [*data.planes, IMAGE_METADATA_NAME]
    }
    job = register_dataset(session, store, data.manifest, uploads, 10**7)
    version = str(job.dataset_version_id)
    page = client.get("/api/v1/datasets", params={"modality": "imaging"}).json()
    assert page["items"][0]["versions"][0]["summary"]["image_count"] == 6

    settings = {
        "group_column": "condition",
        "first_group": "case",
        "second_group": "control",
        "minimum_object_pixels": 20,
    }
    # The engine accepts only imaging data.
    assert submit("image_morphometry", config=settings).status_code == 422
    run = submit("image_morphometry", dataset_version_id=version, config=settings).json()
    worker.run_next()
    body = client.get(f"/api/v1/runs/{run['id']}").json()
    assert body["status"] == "succeeded", body["error"]
    result = client.get(f"/api/v1/runs/{run['id']}/results").json()["result"]
    assert result["image_count"] == 6
    assert result["object_count"] == sum(len(items) for items in data.objects.values())
    assert [image["group"] for image in result["images"]].count("case") == 3
    report = client.get(f"/api/v1/runs/{run['id']}/report").text
    assert "Imaging report" in report
    assert "nothing here classifies, diagnoses" in report


def test_compound_workflow(
    client: TestClient, submit: Submit, worker: Worker, session: Session, store: LocalObjectStore
) -> None:
    data = generate_compounds(SyntheticCompoundConfig(series=3, members=5))
    uploads = {
        COMPOUND_TABLE_NAME: BytesIO(data.table.to_csv(index=False, lineterminator="\n").encode())
    }
    job = register_dataset(session, store, data.manifest, uploads, 10**6)
    version = str(job.dataset_version_id)
    page = client.get("/api/v1/datasets", params={"modality": "compound"}).json()
    assert page["items"][0]["versions"][0]["summary"]["compound_count"] == 15

    # The engine accepts only compound data.
    assert submit("compound_profile").status_code == 422
    run = submit("compound_profile", dataset_version_id=version, config={}).json()
    worker.run_next()
    body = client.get(f"/api/v1/runs/{run['id']}").json()
    assert body["status"] == "succeeded", body["error"]
    result = client.get(f"/api/v1/runs/{run['id']}/results").json()["result"]
    assert result["compound_count"] == 15
    assert len(result["descriptors"]) == 15
    assert result["scaffolds"]
    report = client.get(f"/api/v1/runs/{run['id']}/report").text
    assert "Compound report" in report
    assert "Nothing was measured" in report


def test_microbiome_workflow(
    client: TestClient, submit: Submit, worker: Worker, session: Session, store: LocalObjectStore
) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=30, taxa=60))
    uploads = {
        TABLE_NAME: BytesIO(data.counts.to_csv(lineterminator="\n").encode()),
        TAXON_METADATA_NAME: BytesIO(data.metadata.to_csv(lineterminator="\n").encode()),
    }
    job = register_dataset(session, store, data.manifest, uploads, 10**6)
    version = str(job.dataset_version_id)
    page = client.get("/api/v1/datasets", params={"modality": "microbiome"}).json()
    assert page["items"][0]["versions"][0]["summary"]["sample_count"] == 30

    settings = {
        "group_column": "condition",
        "first_group": "case",
        "second_group": "control",
        "permutations": 99,
    }
    # The engine accepts only microbiome data, and the group column must exist.
    assert submit("microbiome_profile", config=settings).status_code == 422
    assert (
        submit(
            "microbiome_profile",
            dataset_version_id=version,
            config={**settings, "group_column": "nothing"},
        ).status_code
        == 202
    )
    worker.run_next()
    run = submit("microbiome_profile", dataset_version_id=version, config=settings).json()
    worker.run_next()
    body = client.get(f"/api/v1/runs/{run['id']}").json()
    assert body["status"] == "succeeded", body["error"]
    result = client.get(f"/api/v1/runs/{run['id']}/results").json()["result"]
    assert result["sample_count"] == 30
    assert len(result["diversity"]) == 30
    assert result["separation"]["permutations"] == 99
    report = client.get(f"/api/v1/runs/{run['id']}/report").text
    assert "Counts are compositional" in report


def test_structure_workflow(
    client: TestClient, submit: Submit, worker: Worker, session: Session, store: LocalObjectStore
) -> None:
    data = generate_structures(SyntheticStructureConfig(families=2, members=2))
    uploads = {name: BytesIO(text.encode()) for name, text in data.documents.items()}
    job = register_dataset(session, store, data.manifest, uploads, 10**6)
    version = str(job.dataset_version_id)
    page = client.get("/api/v1/datasets", params={"modality": "structure"}).json()
    summary = page["items"][0]["versions"][0]["summary"]
    assert (summary["structure_count"], summary["chain_count"]) == (4, 4)

    # Each engine accepts only its own kind of data.
    assert submit("protein_structure_comparison", config={}).status_code == 422
    assert submit("protein_sequence_analysis", dataset_version_id=version).status_code == 422
    run = submit("protein_structure_comparison", dataset_version_id=version, config={}).json()
    worker.run_next()
    body = client.get(f"/api/v1/runs/{run['id']}").json()
    assert body["status"] == "succeeded", body["error"]
    result = client.get(f"/api/v1/runs/{run['id']}/results").json()["result"]
    assert result["chain_count"] == 4
    assert len(result["clusters"]) == 2
    report = client.get(f"/api/v1/runs/{run['id']}/report").text
    assert "Only alpha carbons are compared" in report


def test_database_search_against_a_registered_reference(
    client: TestClient, submit: Submit, worker: Worker, session: Session, store: LocalObjectStore
) -> None:
    def register_proteins(seed: int, dataset_id: str) -> str:
        data = generate_proteins(
            SyntheticProteinConfig(
                dataset_id=dataset_id, families=2, members=2, length=60, seed=seed
            )
        )
        job = register_dataset(
            session, store, data.manifest, {FASTA_NAME: BytesIO(data.fasta.encode())}, 10**6
        )
        return str(job.dataset_version_id)

    queries = register_proteins(5, "search-queries")
    reference = register_proteins(5, "search-reference")

    def search(version: str, **config: Any) -> Any:
        return submit(
            "protein_database_search",
            dataset_version_id=version,
            config={"reference_dataset_version_id": reference} | config,
        )

    # The reference must exist, hold protein data and not be the dataset under study.
    assert search(queries, reference_dataset_version_id=str(uuid4())).status_code == 404
    assert search(queries, reference_dataset_version_id=queries).status_code == 422
    assert search(reference).status_code == 422
    # The dataset under study must be protein data too.
    assert (
        submit(
            "protein_database_search", config={"reference_dataset_version_id": reference}
        ).status_code
        == 422
    )

    if shutil.which("blastp") is None:
        pytest.skip("BLAST+ is not installed")
    run_id = search(queries).json()["id"]
    while str(worker.run_next()) != run_id:
        pass
    body = client.get(f"/api/v1/runs/{run_id}").json()
    assert body["status"] == "succeeded", body["error"]
    result = client.get(f"/api/v1/runs/{run_id}/results").json()["result"]
    assert result["tool"] == "blastp"
    assert result["query_count"] == 4
    # The two datasets are generated from the same seed, so every query matches its twin.
    assert result["matched_queries"] == 4
    assert result["reference"]["dataset_id"] == "search-reference"
    report = client.get(f"/api/v1/runs/{run_id}/report").text
    assert result["reference"]["content_sha256"] in report


def test_a_run_is_exported_as_one_archive(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    """Everything a reader needs to take the run elsewhere, in one file that opens offline."""
    submitted = submit()
    worker.run_next()
    url = f"/api/v1/runs/{submitted.json()['id']}"
    response = client.get(f"{url}/export")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/zip"
    assert response.headers["content-disposition"].startswith("attachment")
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        names = archive.namelist()
        assert "results.json" in names
        assert "report.md" in names
        assert "README.md" in names
        body = json.loads(archive.read("results.json"))
        assert body["run_id"] == submitted.json()["id"]
        assert body["provenance"]["dataset"]["version"] == 1
        assert body["result"]["models"]
        assert "not clinically validated" in archive.read("report.md").decode()
        specs = [name for name in names if name.endswith(".vl.json")]
        assert specs, names
        # The data travels inside the specification, so a figure draws with no server.
        drawn = json.loads(archive.read(specs[0]))
        assert drawn["data"]["values"] or drawn.get("layer")
        rows = [name for name in names if name.endswith(".csv")]
        assert any(name.startswith("figures/") for name in rows)
    # The whole archive packs the same bytes every time, pictures and all, so two people can
    # compare their copies with a checksum.
    assert client.get(f"{url}/export").content == response.content
    # Asking for no pictures leaves the specifications and the rows.
    lighter = client.get(f"{url}/export", params={"pictures": "false"})
    assert client.get(f"{url}/export", params={"pictures": "false"}).content == lighter.content
    with zipfile.ZipFile(BytesIO(lighter.content)) as archive:
        assert not [name for name in archive.namelist() if name.endswith((".png", ".svg"))]
        assert [name for name in archive.namelist() if name.endswith(".vl.json")]
    assert len(lighter.content) <= len(response.content)


def test_a_comparison_is_exported_with_the_runs_it_compares(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    """One archive holding the comparison, the figure, and each run on its own."""
    first = submit().json()["id"]
    second = submit(seed=1).json()["id"]
    worker.run_next()
    worker.run_next()
    response = client.get(
        "/api/v1/runs/compare/export", params={"run_id": [first, second], "pictures": "false"}
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert {
            "comparison.json",
            "README.md",
            f"runs/{first}/results.json",
            f"runs/{second}/results.json",
            f"runs/{first}/report.md",
            f"runs/{second}/report.md",
            "figures/run_comparison.vl.json",
            "figures/run_comparison.csv",
        } <= names
        assert not [name for name in names if name.endswith((".svg", ".png"))]
        comparison = json.loads(archive.read("comparison.json"))
        assert comparison["config_differences"] == {"seed": {first: 0, second: 1}}
        assert comparison["same_dataset_version"] is True
        readme = archive.read("README.md").decode()
        assert "same version of the dataset, so a difference between them" in readme
        assert first in readme
        body = json.loads(archive.read(f"runs/{first}/results.json"))
        assert body["run_id"] == first
        assert body["result"]["models"]
    # The archive is the same bytes twice, as the single-run one is.
    assert (
        client.get(
            "/api/v1/runs/compare/export",
            params={"run_id": [first, second], "pictures": "false"},
        ).content
        == response.content
    )


def test_the_activity_feed_reports_only_what_has_moved(
    client: TestClient, submit: Submit, worker: Worker
) -> None:
    """A page watching work asks for the changes rather than re-reading every run."""
    start = client.get("/api/v1/runs/activity")
    assert start.status_code == 200, start.text
    watermark = start.json()["watermark"]
    assert start.json()["more"] is False

    first = submit().json()["id"]
    appeared = client.get("/api/v1/runs/activity", params={"since": watermark}).json()
    assert [run["id"] for run in appeared["runs"]] == [first]
    assert appeared["runs"][0]["status"] == "queued"

    # The run is picked up and finishes: the same run moves again, without being resubmitted.
    worker.run_next()
    moved = client.get("/api/v1/runs/activity", params={"since": appeared["watermark"]}).json()
    assert [run["id"] for run in moved["runs"]] == [first]
    assert moved["runs"][0]["status"] == "succeeded"
    assert datetime.fromisoformat(moved["runs"][0]["updated_at"]) > datetime.fromisoformat(
        moved["runs"][0]["created_at"]
    )

    # Nothing has happened since. The watermark is held a little behind the clock, so the run
    # that just finished may come again: repeating a change is allowed, missing one is not.
    quiet = client.get("/api/v1/runs/activity", params={"since": moved["watermark"]}).json()
    assert {run["id"] for run in quiet["runs"]} <= {first}
    assert quiet["watermark"] >= moved["watermark"]


def test_the_activity_feed_says_when_it_has_not_caught_up(
    client: TestClient, submit: Submit
) -> None:
    """A page that filled up carries the watermark it stopped at, not the clock."""
    submitted = [submit().json()["id"] for _ in range(3)]

    page = client.get("/api/v1/runs/activity", params={"limit": 2}).json()
    assert page["more"] is True
    assert [run["id"] for run in page["runs"]] == submitted[:2]
    assert page["watermark"] == page["runs"][-1]["updated_at"]

    rest = client.get(
        "/api/v1/runs/activity", params={"since": page["watermark"], "limit": 5}
    ).json()
    # The watermark is the last run's own moment, so that run comes again rather than the
    # next one being stepped over.
    assert [run["id"] for run in rest["runs"]] == submitted[1:]
    assert rest["more"] is False


def test_the_activity_feed_shows_only_the_projects_a_key_reaches(
    client: TestClient, submit: Submit, engine: Engine
) -> None:
    """The feed is a view of runs, so it is bounded by the same grants as the list is."""
    submit()
    assert client.get("/api/v1/runs/activity").json()["runs"]

    with create_session_factory(engine)() as session:
        _, token = create_key(session, "tests-reader", "reader")
    narrow = client.get("/api/v1/runs/activity", headers={"Authorization": f"Bearer {token}"})
    assert narrow.status_code == 200, narrow.text
    # A reader with no grant reaches no project, so no run has moved as far as it can see.
    assert narrow.json()["runs"] == []


def test_a_stage_moving_counts_as_activity(
    client: TestClient, submit: Submit, engine: Engine
) -> None:
    """A long run reports its progress by its stage, which is why finished_at is not enough."""
    run_id = submit().json()["id"]
    before = client.get("/api/v1/runs/activity").json()["runs"][0]["updated_at"]

    with create_session_factory(engine)() as session:
        session.execute(
            update(AnalysisRun).where(AnalysisRun.id == UUID(run_id)).values(stage="fitting")
        )
        session.commit()

    after = client.get(f"/api/v1/runs/{run_id}").json()
    assert after["stage"] == "fitting"
    assert datetime.fromisoformat(after["updated_at"]) > datetime.fromisoformat(before)
    assert after["finished_at"] is None
