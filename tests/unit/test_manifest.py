from typing import Any

import pytest
from pydantic import ValidationError

from nexus.datasets.manifest import DatasetManifest
from nexus.datasets.synthetic import SyntheticDataset
from nexus.datasets.synthetic_images import SyntheticImageConfig, generate_images
from nexus.datasets.synthetic_microbiome import (
    SyntheticMicrobiomeConfig,
    generate_microbiome,
)
from nexus.datasets.synthetic_proteins import SyntheticProteinConfig, generate_proteins
from nexus.datasets.synthetic_structures import (
    SyntheticStructureConfig,
    generate_structures,
)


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


def test_a_structure_set_holds_nothing_but_structures(document: dict[str, Any]) -> None:
    structures = generate_structures(SyntheticStructureConfig()).manifest.model_dump(mode="json")
    structures["files"][0]["role"] = "sample_metadata"
    with pytest.raises(ValidationError, match="must be a structure_model"):
        DatasetManifest.model_validate(structures)


def test_a_gallery_has_no_measurement(document: dict[str, Any]) -> None:
    gallery = generate_images(
        SyntheticImageConfig(dataset_id="synthetic-gallery")
    ).manifest.model_dump(mode="json")
    gallery["measurement"] = document["measurement"]
    with pytest.raises(ValidationError, match="'measurement' does not apply to imaging"):
        DatasetManifest.model_validate(gallery)


def test_only_a_gallery_describes_its_imaging(document: dict[str, Any]) -> None:
    document["imaging"] = {"planes_are": "channel"}
    with pytest.raises(ValidationError, match="'imaging' does not apply to"):
        DatasetManifest.model_validate(document)


def test_a_microbiome_table_holds_counts() -> None:
    counts = generate_microbiome(
        SyntheticMicrobiomeConfig(dataset_id="synthetic-counts")
    ).manifest.model_dump(mode="json")
    counts["measurement"]["value_scale"] = "log2"
    with pytest.raises(ValidationError, match="must hold read counts"):
        DatasetManifest.model_validate(counts)
