from typing import Any

import pytest
from pydantic import ValidationError

from nexus.datasets.manifest import DatasetManifest
from nexus.datasets.synthetic import SyntheticDataset
from nexus.datasets.synthetic_proteins import SyntheticProteinConfig, generate_proteins


@pytest.fixture
def document(small_dataset: SyntheticDataset) -> dict[str, Any]:
    return small_dataset.manifest.model_dump(mode="json")


def test_manifest_round_trips(document: dict[str, Any]) -> None:
    assert DatasetManifest.model_validate(document).model_dump(mode="json") == document


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("access", "controlled_access", True),
        ("access", "classification", "restricted"),
        ("access", "license_or_terms", "  "),
        ("source", "retrieved_at", "YYYY-MM-DD"),
        ("source", "url", "javascript:alert(1)"),
        ("study", "sample_count", 0),
        ("measurement", "value_scale", "guess"),
        (None, "dataset_id", "../escape"),
        (None, "unknown_key", 1),
        (None, "measurement", None),
        (None, "files", []),
    ],
)
def test_invalid_manifests_are_rejected(
    document: dict[str, Any], section: str | None, key: str, value: object
) -> None:
    (document[section] if section else document)[key] = value
    with pytest.raises(ValidationError):
        DatasetManifest.model_validate(document)


@pytest.mark.parametrize("name", ["../x.csv", "a/b.csv", "a\\b.csv", ".hidden", "x\0.csv", ""])
def test_file_names_cannot_contain_paths(document: dict[str, Any], name: str) -> None:
    document["files"][0]["name"] = name
    with pytest.raises(ValidationError):
        DatasetManifest.model_validate(document)


def test_matrix_fields_do_not_apply_to_proteins(document: dict[str, Any]) -> None:
    proteins = generate_proteins(SyntheticProteinConfig()).manifest.model_dump(mode="json")
    proteins["measurement"] = document["measurement"]
    with pytest.raises(ValidationError, match="do not apply to protein"):
        DatasetManifest.model_validate(proteins)


def test_file_roles_must_be_complete_and_names_unique(document: dict[str, Any]) -> None:
    document["files"][1]["role"] = "expression_matrix"
    with pytest.raises(ValidationError, match="exactly one"):
        DatasetManifest.model_validate(document)
    document["files"][1] = document["files"][0]
    with pytest.raises(ValidationError, match="unique"):
        DatasetManifest.model_validate(document)
